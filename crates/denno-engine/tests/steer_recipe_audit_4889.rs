//! task 4889: denno-engine の steering / abliteration / intervention レシピと
//! ホットスワップの敵対 CPU 監査。
//!
//! task 4829 は `set_apply` / `set_rules` の数値経路 (多項合成の f32 桁あふれ) を
//! 直した。ここではその周辺、とくに **レシピのファイル読み込み** と **ホット
//! スワップ** を CPU-only・決定的に固定する:
//!
//! 1. ファイル安全: 壊れた JSON / NUL / 空 / ディレクトリ / 非通常ファイル
//!    (ソケット) / 上限超過のファイルは `from_file` が fail-closed で弾き、
//!    ハングも巨大確保もしない。`load_file` も非通常ファイルを読まない。
//! 2. 層番号: 範囲外 (`layer_to > n_layer`)・逆転 (`from > to`)・巨大値
//!    (`usize::MAX` / `1<<21`) はレシピの段階か適用の段階で拒否。
//! 3. 埋め込みベクトル: 次元違い / 本体長違い / NaN・Inf / 極端スケール
//!    (係数×平均が f32 桁あふれ) は適用を組む前に拒否。全ゼロ方向の project は
//!    残差を 1 ビットも変えない。
//! 4. ディスク再読込: 同じ名前を宣言する .dns は一覧で一意化し、名前が不正な
//!    .dns は読み込まない。
//! 5. ホットスワップ: clear は厳密な baseline へ戻し、並行 set/clear/apply で
//!    パニック・torn state を起こさない。

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use denno_engine::model::steer::{
    self, Mode, RuleSpec, Shape, Snapshot, SteerRecipe, SteerState, Term, MAX_NAME,
    MAX_RECIPE_BYTES,
};

/// グローバル (env / スナップショット / 適用) を触るテストの直列化。
static LOCK: Mutex<()> = Mutex::new(());

const MODEL: &str = "audit-4889";
const N_LAYER: usize = 4;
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

fn tmpdir(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("denno-audit-4889-{}-{tag}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("一時ディレクトリ");
    dir
}

fn setup(tag: &str) -> (PathBuf, Shape) {
    let dir = tmpdir(tag);
    std::env::set_var("DENNO_STEER_DIR", &dir);
    std::env::remove_var("DENNO_STEER_APPLY");
    std::env::remove_var("DENNO_STEER_RECORD");
    std::env::remove_var("DENNO_STEER_ORTHO");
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

/// 1 トークンぶんの残差 (`[layer][stream][n_embd]`)。
fn residual() -> Vec<f32> {
    let mut h: Vec<f32> = (0..N_LAYER * STRIDE)
        .map(|i| 0.25 + 0.5 * i as f32)
        .collect();
    h[0] = -0.0;
    h[1] = 0.0;
    h
}

/// 最小の正しいレシピ JSON。
fn base_recipe(patch: serde_json::Value) -> serde_json::Value {
    let mut v = serde_json::json!({
        "version": 1,
        "name": "rc",
        "mode": "project",
        "alpha": 0.5,
        "layer_from": 0,
        "layer_to": 2,
        "terms": [{ "snapshot": "A", "coef": 1.0 }],
    });
    for (k, x) in patch.as_object().unwrap() {
        if x.is_null() {
            v.as_object_mut().unwrap().remove(k);
        } else {
            v.as_object_mut().unwrap().insert(k.clone(), x.clone());
        }
    }
    v
}

fn snapshot_named(s: &Shape, name: &str, fill: f32) -> Snapshot {
    Snapshot {
        name: name.to_string(),
        tokens: 1,
        created: 1,
        model: MODEL.to_string(),
        layers: s.n_layer,
        n_hc: s.n_hc,
        n_embd: s.n_embd,
        mean: vec![fill; s.len()],
    }
}

// ---------------------------------------------------------------------------
// 1. ファイル安全
// ---------------------------------------------------------------------------

#[test]
fn recipe_file_rejects_corrupt_and_non_regular() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, _s) = setup("file");

    // 壊れた / 空 / NUL / UTF-8 でないバイト列。
    for (name, bytes) in [
        ("bad.json", b"not json".as_slice()),
        ("empty.json", b"".as_slice()),
        ("nul.json", b"\0\0\0\0".as_slice()),
        ("binary.json", &[0xff, 0xfe, 0x00, 0x80][..]),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        assert!(
            SteerRecipe::from_file(&p).is_err(),
            "{name} が通った (壊れた入力)"
        );
    }

    // ディレクトリは「通常ファイルでない」で拒否 (read_to_string の I/O エラー以前)。
    let sub = dir.join("subdir");
    std::fs::create_dir_all(&sub).unwrap();
    let e = SteerRecipe::from_file(&sub).expect_err("ディレクトリが通った");
    assert!(e.contains("通常ファイルでない"), "メッセージ: {e}");

    // 非通常ファイル (Unix ソケット) は開かずに拒否する (FIFO ハングの代理)。
    #[cfg(unix)]
    {
        use std::os::unix::net::UnixListener;
        let sock = dir.join("sock.json");
        let _listener = UnixListener::bind(&sock).expect("ソケット作成");
        let e = SteerRecipe::from_file(&sock).expect_err("ソケットが通った");
        assert!(e.contains("通常ファイルでない"), "メッセージ: {e}");
        // `load_file` (DNSTEER1) も同じく開かない。
        assert!(
            steer::load_file(&sock).is_err(),
            "load_file が非通常ファイルを読んだ"
        );
    }

    // 上限超過は metadata だけで拒否する (読み込まない)。スパースファイルで作る。
    let big = dir.join("big.json");
    let f = std::fs::File::create(&big).unwrap();
    f.set_len(MAX_RECIPE_BYTES + 1).unwrap();
    drop(f);
    let e = SteerRecipe::from_file(&big).expect_err("上限超過が通った");
    assert!(e.contains("大きすぎる"), "メッセージ: {e}");

    // 正しいレシピはファイル経由でも読める (ガードが正当な入力を壊していない)。
    let ok = dir.join("ok.json");
    std::fs::write(
        &ok,
        serde_json::to_string(&base_recipe(serde_json::json!({}))).unwrap(),
    )
    .unwrap();
    assert!(
        SteerRecipe::from_file(&ok).is_ok(),
        "正しいレシピが弾かれた"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn recipe_names_reject_traversal_and_overlong() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, _s) = setup("names");

    // 名前はパスに使うので、区切り / '.' 始まり / 過長 / 空は拒否。
    for bad in ["../evil", "a/b", ".hidden", "", "has space", "tab\tname"] {
        assert!(
            SteerRecipe::from_json(&base_recipe(serde_json::json!({ "name": bad }))).is_err(),
            "レシピ名 {bad:?} が通った"
        );
    }
    let long = "a".repeat(MAX_NAME + 1);
    assert!(
        SteerRecipe::from_json(&base_recipe(serde_json::json!({ "name": long }))).is_err(),
        "過長なレシピ名が通った"
    );

    // 項の参照先の名前も同じ規則。
    for bad in ["../evil", "a/b"] {
        let v = base_recipe(serde_json::json!({
            "terms": [{ "snapshot": bad, "coef": 1.0 }]
        }));
        assert!(
            SteerRecipe::from_json(&v).is_err(),
            "項の参照名 {bad:?} が通った"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 2. 層番号
// ---------------------------------------------------------------------------

#[test]
fn recipe_layer_index_edges() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("layers");
    record("A", &s, &nonzero_row(&s, 0.5));

    // 逆転はレシピの段階で拒否。
    assert!(
        SteerRecipe::from_json(&base_recipe(serde_json::json!({
            "layer_from": 3, "layer_to": 2
        })))
        .is_err(),
        "from > to が通った"
    );
    // 1<<20 を超える層番号は recipe_usize が拒否 (メモリ保護)。
    for k in ["layer_from", "layer_to"] {
        let v = base_recipe(serde_json::json!({ k: (1u64 << 21) }));
        assert!(SteerRecipe::from_json(&v).is_err(), "{k} = 1<<21 が通った");
    }
    // 層数ちょうどは通る (to は排他)。
    assert!(
        SteerRecipe::from_json(&base_recipe(serde_json::json!({
            "layer_from": 0, "layer_to": N_LAYER
        })))
        .is_ok(),
        "to == n_layer が弾かれた"
    );

    // 適用時: to > n_layer は拒否。
    let mut wide = SteerRecipe::from_json(&base_recipe(serde_json::json!({}))).unwrap();
    wide.layer_to = s.n_layer + 1;
    assert!(
        SteerState::new().apply_recipe(&wide).is_err(),
        "layer_to > n_layer が適用された"
    );

    // 適用時: usize::MAX の from は (to=1 でも) from > to で拒否。
    let mut huge = SteerRecipe::from_json(&base_recipe(serde_json::json!({}))).unwrap();
    huge.layer_from = usize::MAX;
    huge.layer_to = 1;
    assert!(
        SteerState::new().apply_recipe(&huge).is_err(),
        "usize::MAX の from が適用された"
    );

    // 適用時: usize::MAX の to は層数超過で拒否。
    let mut huge_to = SteerRecipe::from_json(&base_recipe(serde_json::json!({}))).unwrap();
    huge_to.layer_to = usize::MAX;
    assert!(
        SteerState::new().apply_recipe(&huge_to).is_err(),
        "usize::MAX の to が適用された"
    );

    assert!(steer::apply_status().is_none(), "拒否後に適用が残った");
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 3. 埋め込みベクトル
// ---------------------------------------------------------------------------

#[test]
fn recipe_embedded_vector_edges() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("embedded");
    record("A", &s, &nonzero_row(&s, 0.5));

    // NaN / Inf を含む埋め込みは from_json が拒否する。
    for bad_fill in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let snap = snapshot_named(&s, "A", bad_fill);
        let b64 = steer::base64_encode(&steer::encode_snapshot(&snap));
        let v = base_recipe(serde_json::json!({ "snapshots": { "A": b64 } }));
        assert!(
            SteerRecipe::from_json(&v).is_err(),
            "非有限 mean ({bad_fill}) の埋め込みが通った"
        );
    }

    // 埋め込み同士の形が揃っていなければ拒否。
    let mut a = snapshot_named(&s, "A", 1.0);
    let mut b = snapshot_named(&s, "B", 1.0);
    a.layers = N_LAYER;
    b.layers = N_LAYER + 1;
    b.mean = vec![1.0; b.layers * N_HC * N_EMBD];
    let v = base_recipe(serde_json::json!({
        "snapshots": {
            "A": steer::base64_encode(&steer::encode_snapshot(&a)),
            "B": steer::base64_encode(&steer::encode_snapshot(&b)),
        },
        "terms": [{ "snapshot": "A", "coef": 1.0 }, { "snapshot": "B", "coef": -1.0 }],
    }));
    assert!(
        SteerRecipe::from_json(&v).is_err(),
        "形の揃わない埋め込みが通った"
    );

    // 本体長が違う埋め込みは load_embedded が拒否する (プログラム構築)。
    let mut r = SteerRecipe {
        name: "len".into(),
        description: None,
        model_id: Some(MODEL.into()),
        mode: Mode::Project,
        alpha: 1.0,
        layer_from: 0,
        layer_to: 2,
        terms: vec![term("A", 1.0)],
        snapshots: Vec::new(),
    };
    let mut short = snapshot_named(&s, "A", 1.0);
    short.mean.pop();
    r.snapshots = vec![short];
    assert!(
        SteerState::new().apply_recipe(&r).is_err(),
        "本体長の違う埋め込みが適用された"
    );

    // 極端スケール: 係数 1e30 × 平均 1e38 は f32 で Inf → 適用を組む前に拒否。
    let mut extreme = SteerRecipe {
        name: "ext".into(),
        description: None,
        model_id: Some(MODEL.into()),
        mode: Mode::Subtract,
        alpha: 1.0,
        layer_from: 0,
        layer_to: 2,
        terms: vec![term("huge", 1e30)],
        snapshots: vec![snapshot_named(&s, "huge", 1e38)],
    };
    let e = SteerState::new()
        .apply_recipe(&extreme)
        .expect_err("1e30 * 1e38 の適用が通った");
    assert!(!e.is_empty());
    extreme.snapshots[0].name = "huge2".into();
    extreme.terms = vec![term("huge2", 1e30)];
    assert!(
        SteerState::new().apply_recipe(&extreme).is_err(),
        "極端スケールが二度目も通った"
    );
    assert!(
        steer::apply_status().is_none(),
        "極端スケール後に適用が残った"
    );

    // 全ゼロ方向の project は vhat が全ゼロで、残差を 1 ビットも変えない。
    record("zero", &s, &vec![0.0f32; STRIDE]);
    let st = steer::set_apply(vec![term("zero", 1.0)], 0, N_LAYER, 1.0, Mode::Project)
        .expect("全ゼロ方向の project が通った");
    let a = st.apply.as_ref().expect("適用がある");
    assert!(
        a.vhat.iter().all(|&x| x == 0.0),
        "全ゼロ方向で vhat が非ゼロ"
    );
    let h0 = residual();
    for il in 0..N_LAYER {
        let mut h = h0.clone();
        a.apply_one(il, &mut h);
        assert_eq!(bits(&h), bits(&h0), "層 {il} が変わった");
        assert!(h.iter().all(|x| x.is_finite()), "NaN/Inf が出た");
    }
    let _ = steer::clear_apply();

    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 4. ディスク再読込 (重複名・不正名)
// ---------------------------------------------------------------------------

#[test]
fn reload_dedups_names_and_skips_invalid() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("reload");

    // 同じ内部名 "dup" を宣言する 2 ファイル。一覧では 1 本に畳む。
    for fname in ["a1.dns", "b2.dns"] {
        let snap = snapshot_named(&s, "dup", 0.5);
        std::fs::write(dir.join(fname), steer::encode_snapshot(&snap)).unwrap();
    }
    // 名前が不正 (パス区切り) な .dns は読み込まない。
    let evil = snapshot_named(&s, "../evil", 0.5);
    std::fs::write(dir.join("evil.dns"), steer::encode_snapshot(&evil)).unwrap();
    // 壊れた .dns も無視。
    std::fs::write(dir.join("corrupt.dns"), b"garbage").unwrap();
    // 正常な 1 本。
    let good = snapshot_named(&s, "ok", -0.25);
    std::fs::write(dir.join("ok.dns"), steer::encode_snapshot(&good)).unwrap();

    steer::reload_snapshots();

    let names: Vec<String> = steer::snapshots().iter().map(|x| x.name.clone()).collect();
    assert_eq!(
        names.iter().filter(|n| n.as_str() == "dup").count(),
        1,
        "重複名が畳まれていない: {names:?}"
    );
    assert!(
        names.iter().any(|n| n == "ok"),
        "正常な .dns が読まれていない"
    );
    assert!(
        !names.iter().any(|n| n.contains('/') || n == ".."),
        "不正名が読み込まれた: {names:?}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 5. ホットスワップ
// ---------------------------------------------------------------------------

#[test]
fn clear_restores_exact_baseline() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("baseline");
    record("A", &s, &nonzero_row(&s, 0.5));

    let h0 = residual();
    let baseline = {
        let mut h = h0.clone();
        // 何も適用していないときの「出力」= そのまま。
        if let Some(st) = steer::active() {
            if let Some(a) = st.apply.as_ref() {
                for il in 0..N_LAYER {
                    a.apply_one(il, &mut h);
                }
            }
        }
        h
    };
    assert_eq!(bits(&baseline), bits(&h0), "初期状態で残差が変わった");

    // 適用すると出力が変わる。
    let st = steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, 1.0, Mode::Subtract).expect("適用");
    let changed = {
        let a = st.apply.as_ref().unwrap();
        let mut h = h0.clone();
        for il in 0..N_LAYER {
            a.apply_one(il, &mut h);
        }
        h
    };
    assert_ne!(bits(&changed), bits(&h0), "適用したのに残差が変わらない");

    // clear すると baseline と 1 ビット一致に戻り、入口も閉じる。
    let before = steer::snapshot().epoch;
    let _ = steer::clear_apply();
    assert!(!steer::active().is_some(), "clear 後も active が Some");
    assert!(!steer::apply_on(), "clear 後も apply_on が真");
    assert!(steer::apply_status().is_none(), "clear 後も status が残る");
    assert!(
        steer::snapshot().epoch > before,
        "clear で epoch が進まない"
    );
    let after = {
        let mut h = h0.clone();
        if let Some(st) = steer::active() {
            if let Some(a) = st.apply.as_ref() {
                for il in 0..N_LAYER {
                    a.apply_one(il, &mut h);
                }
            }
        }
        h
    };
    assert_eq!(
        bits(&after),
        bits(&baseline),
        "clear が baseline に戻らない"
    );

    // set/clear を繰り返しても baseline は動かない。
    for _ in 0..8 {
        steer::set_rules(vec![RuleSpec {
            terms: vec![term("A", 1.0)],
            from: 0,
            to: N_LAYER,
            alpha: 0.5,
            mode: Mode::Project,
        }])
        .expect("重ね掛け");
        let _ = steer::clear_apply();
        let mut h = h0.clone();
        if let Some(st) = steer::active() {
            if let Some(a) = st.apply.as_ref() {
                for il in 0..N_LAYER {
                    a.apply_one(il, &mut h);
                }
            }
        }
        assert_eq!(bits(&h), bits(&baseline), "反復後に baseline が動いた");
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn concurrent_hot_swap_has_no_torn_state() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("concurrent");
    record("A", &s, &nonzero_row(&s, 0.5));
    record("B", &s, &nonzero_row(&s, -0.25));

    let iters = 300usize;
    let h0 = Arc::new(residual());
    let mut handles = Vec::new();

    // 書き手: set_apply / set_rules / clear を回す。
    {
        let s = s;
        handles.push(thread::spawn(move || {
            for i in 0..iters {
                let mode = if i % 2 == 0 {
                    Mode::Subtract
                } else {
                    Mode::Project
                };
                if i % 4 == 0 {
                    let _ = steer::set_rules(vec![RuleSpec {
                        terms: vec![term("A", 1.0)],
                        from: 0,
                        to: N_LAYER,
                        alpha: 0.25,
                        mode,
                    }]);
                } else {
                    let _ = steer::set_apply(vec![term("B", 1.0)], 0, N_LAYER, 0.5, mode);
                }
                if i % 5 == 0 {
                    let _ = steer::clear_apply();
                }
                let _ = s.n_layer;
            }
        }));
    }

    // 読み手: 各スレッドは取得した Arc を保持し、後で同じ Arc を再適用して
    // 出力が一致することを確かめる (Arc は不変なので torn state は起こらない)。
    for t in 0..4 {
        let h0 = Arc::clone(&h0);
        let s = s;
        handles.push(thread::spawn(move || {
            for i in 0..iters {
                let Some(st) = steer::active() else { continue };
                let Some(a) = st.apply.as_ref() else { continue };
                let mut h1 = (*h0).clone();
                for il in 0..s.n_layer {
                    if a.covers(il) {
                        a.apply_one(il, &mut h1);
                    }
                }
                // 他のスレッドが set/clear しても、保持した Arc の結果は不変。
                let mut h2 = (*h0).clone();
                for il in 0..s.n_layer {
                    if a.covers(il) {
                        a.apply_one(il, &mut h2);
                    }
                }
                assert_eq!(bits(&h1), bits(&h2), "スレッド {t} iter {i}: torn state");
                assert!(
                    h1.iter().all(|x| x.is_finite()),
                    "スレッド {t} iter {i}: NaN/Inf"
                );
                let _ = steer::apply_status();
                let _ = steer::snapshots();
            }
        }));
    }

    for (i, h) in handles.into_iter().enumerate() {
        h.join()
            .unwrap_or_else(|_| panic!("スレッド {i} が panic した"));
    }

    let _ = steer::clear_apply();
    assert!(steer::apply_status().is_none(), "並行実行後に適用が残った");
    assert!(!steer::apply_on(), "並行実行後に apply_on が真");

    std::fs::remove_dir_all(&dir).ok();
}
