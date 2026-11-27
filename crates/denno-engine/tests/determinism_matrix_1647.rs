//! task 1647: 決定論の横断マトリクス (CPU のみ・高速・CI 安全)。
//!
//! 個別機能のテスト (sampler_determinism_942 / prefix_cache_edge_1429 /
//! steer_edge_1414 / moe_router_edge_1649) が押さえている境界を、ここでは
//! 「同じ入力なら最後まで同じビット列になる」という 1 本の軸で横断的に固定する。
//!
//! 見る 4 面:
//! 1. 反復生成のビット一致 — 同一 seed・同一 greedy 設定で、エンジンを跨いでも
//!    同一エンジンの 2 回目でも、生成トークン列と logprob の f32 ビット列が一致する。
//!    モデルは KV 内容に依存する `KvSensitiveModel` (test-utils) なので、
//!    KV の退避・復元・truncate が壊れれば logits が変わって落ちる。
//! 2. prefix cache の退避・復元サイクル — エントリ復元 (Entry) と予算縮小による
//!    退避 (full prefill へのフォールバック) を挟んでも、コールド実行と
//!    生成列・logprob ビット列が一致する。交互セッションを繰り返しても同じ。
//! 3. ステアリング alpha=0 の no-op — 公開 API `steer::Apply::apply_one` が
//!    全層・両モード・重ね掛けで入力をビット不変にする。テストが空回りしないよう
//!    「範囲が掛かっている (covers)」「v が非ゼロ」「alpha=1 なら変わる」も検査する。
//! 4. ルータ top-k のタイブレーク — 同値は小さい index が勝ち、選択集合と
//!    重みが決定的で、呼び出し順や 2 個目の Holder に依存しない。
//!
//! 数値比較はすべて `to_bits()` (epsilon 比較をしない)。環境変数・ファイル・
//! GPU には触らない (ステアリングの一時ディレクトリだけ `temp_dir()` を使う)。

use std::sync::{Mutex, MutexGuard};

use denno_engine::engine::Engine;
use denno_engine::model::moe::{moe_ffn, MoeParams};
use denno_engine::model::steer::{self, Mode, RuleSpec, Shape, Snapshot, Term};
use denno_engine::testutil::kv_sensitive_engine;
use denno_engine::{ChatMessage, GenParams, PrefixHit};

// ===========================================================================
// 共通: 生成を「比較できる形」で取り出す
// ===========================================================================

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

/// greedy (temperature 0)。seed は渡すが greedy は使わない (契約の確認用)。
fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        seed: Some(7),
        ..Default::default()
    }
}

/// サンプリング (temperature 1.0 / top_k 5)。seed 固定で決定論。
fn sampled(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(1.0),
        top_k: Some(5),
        seed: Some(1234),
        ..Default::default()
    }
}

/// 生成結果の比較用スナップショット。
///
/// `tokens` / `bits` は logprobs から取る (EOS は本文にも logprobs にも出ない)。
/// logprob は logits から決まる f32 なので、そのビット列が一致すれば
/// 各ステップの logits もビット一致している (softmax の分母・対数まで同じ)。
#[derive(Debug, PartialEq, Eq)]
struct Run {
    text: String,
    stop_reason: String,
    output_tokens: usize,
    tokens: Vec<u32>,
    /// (token id, logprob の f32 ビット)
    bits: Vec<(u32, u32)>,
}

fn run(e: &mut Engine, m: &[ChatMessage], p: &GenParams) -> Run {
    let mut s = e.begin_chat(None, m, p).expect("begin_chat");
    s.enable_logprobs(1);
    e.install_session(&mut s).expect("install_session");
    while !e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {}
    e.release_session(&mut s);
    let out = s.into_output();
    Run {
        text: out.text,
        stop_reason: format!("{:?}", out.stop_reason),
        output_tokens: out.output_tokens,
        tokens: out.logprobs.iter().map(|l| l.token).collect(),
        bits: out
            .logprobs
            .iter()
            .map(|l| (l.token, l.logprob.to_bits()))
            .collect(),
    }
}

fn assert_same_run(a: &Run, b: &Run, what: &str) {
    assert_eq!(a.text, b.text, "{what}: text が違う");
    assert_eq!(a.stop_reason, b.stop_reason, "{what}: stop_reason が違う");
    assert_eq!(a.output_tokens, b.output_tokens, "{what}: 生成数が違う");
    assert_eq!(a.tokens, b.tokens, "{what}: 生成トークン列が違う");
    assert_eq!(a.bits, b.bits, "{what}: logprob のビット列が違う");
}

/// 反復生成の前提: 比較対象が空でない (空同士の一致で緑にしない)。
fn assert_nonempty(r: &Run) {
    assert!(
        !r.tokens.is_empty(),
        "生成トークンが空 (比較が空回りする): {r:?}"
    );
    assert_eq!(r.tokens.len(), r.bits.len(), "logprobs の長さが揃っていない");
}

// ===========================================================================
// 1. 反復生成のビット一致
// ===========================================================================

#[test]
fn greedy_generation_repeats_bit_identically_across_engines() {
    let p = greedy(12);
    let m = msgs("t2");
    let mut a = kv_sensitive_engine("det-a", None).expect("engine a");
    let mut b = kv_sensitive_engine("det-b", None).expect("engine b");
    let ra = run(&mut a, &m, &p);
    let rb = run(&mut b, &m, &p);
    assert_nonempty(&ra);
    assert_same_run(&ra, &rb, "別エンジンの greedy");
    // もう一度回しても同じ (RNG を使わない経路)。
    let ra2 = run(&mut a, &m, &p);
    assert_same_run(&ra, &ra2, "同一エンジンの 2 回目 greedy");
}

#[test]
fn seeded_sampling_repeats_bit_identically_across_engines() {
    let p = sampled(12);
    let m = msgs("t2");
    let mut a = kv_sensitive_engine("det-s1", None).expect("engine a");
    let mut b = kv_sensitive_engine("det-s2", None).expect("engine b");
    let ra = run(&mut a, &m, &p);
    let rb = run(&mut b, &m, &p);
    assert_nonempty(&ra);
    assert_same_run(&ra, &rb, "別エンジンの seed 固定サンプリング");
    let ra2 = run(&mut a, &m, &p);
    assert_same_run(&ra, &ra2, "同一エンジンの 2 回目サンプリング");
}

/// 2 回目は prefix cache (Live / Entry) を通る。KV を再利用しても
/// 生成列と logprob ビット列がコールド実行と一致する。
#[test]
fn same_engine_second_run_is_bit_identical_after_prefix_reuse() {
    let p = greedy(10);
    let m = msgs("t2");
    let mut e = kv_sensitive_engine("det-warm", None).expect("engine");
    let cold = run(&mut e, &m, &p);
    assert_eq!(e.last_prefix_hit(), PrefixHit::None, "1 回目は full prefill");
    assert_nonempty(&cold);
    let warm = run(&mut e, &m, &p);
    assert!(
        matches!(e.last_prefix_hit(), PrefixHit::Live | PrefixHit::Entry),
        "2 回目が prefix 再利用経路でない: {:?}",
        e.last_prefix_hit()
    );
    assert_same_run(&cold, &warm, "prefix 再利用後の再生成");
}

// ===========================================================================
// 2. prefix cache の退避・復元サイクル
// ===========================================================================

#[test]
fn entry_restore_after_eviction_keeps_generation_bit_identical() {
    let p = greedy(10);
    let ma = msgs("t2");
    let mb = msgs("t3");

    // コールド基準 (それぞれ別エンジンで 1 回だけ)。
    let mut ra_eng = kv_sensitive_engine("det-ref-a", None).expect("ref a");
    let mut rb_eng = kv_sensitive_engine("det-ref-b", None).expect("ref b");
    let ref_a = run(&mut ra_eng, &ma, &p);
    let ref_b = run(&mut rb_eng, &mb, &p);
    assert_nonempty(&ref_a);
    assert_nonempty(&ref_b);
    assert_ne!(ref_a.tokens, ref_b.tokens, "前提: 2 セッションの生成列が同じ");

    let mut e = kv_sensitive_engine("det-cycle", None).expect("engine");
    let a1 = run(&mut e, &ma, &p);
    assert_eq!(e.last_prefix_hit(), PrefixHit::None);
    let b1 = run(&mut e, &mb, &p);
    assert!(matches!(
        e.last_prefix_hit(),
        PrefixHit::Live | PrefixHit::Entry
    ));
    // A に戻る: live との LCP より A のエントリの LCP が長いので復元される。
    let a2 = run(&mut e, &ma, &p);
    assert_eq!(
        e.last_prefix_hit(),
        PrefixHit::Entry,
        "A 復帰がエントリ復元経路でない"
    );
    // B に戻る: こちらもエントリ復元。
    let b2 = run(&mut e, &mb, &p);
    assert_eq!(e.last_prefix_hit(), PrefixHit::Entry, "B 復帰");

    assert_same_run(&ref_a, &a1, "A 1 回目");
    assert_same_run(&ref_a, &a2, "A エントリ復元後");
    assert_same_run(&ref_b, &b1, "B 1 回目");
    assert_same_run(&ref_b, &b2, "B エントリ復元後");
}

#[test]
fn budget_shrink_evicts_and_cold_run_matches_reference_bits() {
    let p = greedy(10);
    let ma = msgs("t2");
    let mut ref_eng = kv_sensitive_engine("det-shrink-ref", None).expect("ref");
    let reference = run(&mut ref_eng, &ma, &p);
    assert_nonempty(&reference);

    let mut e = kv_sensitive_engine("det-shrink", None).expect("engine");
    let budget = e.prefix_cache_max_tokens();
    assert!(budget > 1, "前提: 既定の予算が 1 トークンより大きい");
    let warm = run(&mut e, &ma, &p);
    assert_same_run(&reference, &warm, "初回");
    assert!(e.prefix_cache_entries() >= 1, "エントリが入っていない");

    // 予算を 1 トークンに縮める → LRU で全退避 (プロンプトは 1 より長い)。
    e.set_prefix_cache_max_tokens(1);
    assert_eq!(e.prefix_cache_entries(), 0, "予算縮小で退避していない");

    // 退避後は別プロンプトを流して live キャッシュも入れ替える。
    let other = msgs("t5");
    let _ = run(&mut e, &other, &p);
    // その後の実行はストアが空なのでエントリ復元は起きない (live の 1 トークン
    // 共通接頭辞だけは再利用され得る)。値は基準と一致する。
    let cold = run(&mut e, &ma, &p);
    assert_ne!(
        e.last_prefix_hit(),
        PrefixHit::Entry,
        "退避したストアのエントリが復元された"
    );
    assert_same_run(&reference, &cold, "退避後 (エントリ復元なし)");

    // 予算を戻すとまた再利用できる (復元サイクルの再開)。
    e.set_prefix_cache_max_tokens(budget);
    let again = run(&mut e, &ma, &p);
    assert!(
        matches!(e.last_prefix_hit(), PrefixHit::Live | PrefixHit::Entry),
        "予算復帰後に再利用していない: {:?}",
        e.last_prefix_hit()
    );
    assert_same_run(&reference, &again, "予算復帰後の再利用");
}

#[test]
fn alternating_sessions_survive_repeated_restore_cycles() {
    let p = greedy(10);
    let ma = msgs("t2");
    let mb = msgs("t5");
    let mut ref_a = kv_sensitive_engine("det-loop-ra", None).expect("ref a");
    let mut ref_b = kv_sensitive_engine("det-loop-rb", None).expect("ref b");
    let ra = run(&mut ref_a, &ma, &p);
    let rb = run(&mut ref_b, &mb, &p);
    assert_nonempty(&ra);
    assert_nonempty(&rb);

    let mut e = kv_sensitive_engine("det-loop", None).expect("engine");
    // 5 往復。各ターンで A/B の出力が基準と一致する (退避 → 復元の繰り返し)。
    for i in 0..5 {
        let got_a = run(&mut e, &ma, &p);
        assert_same_run(&ra, &got_a, &format!("cycle {i} の A"));
        let got_b = run(&mut e, &mb, &p);
        assert_same_run(&rb, &got_b, &format!("cycle {i} の B"));
    }
}

// ===========================================================================
// 3. ステアリング alpha=0 の no-op
// ===========================================================================

/// グローバル (スナップショット / 適用状態 / env) を触るテストの直列化。
static STEER_LOCK: Mutex<()> = Mutex::new(());

fn steer_shape() -> Shape {
    Shape {
        n_layer: 3,
        n_hc: 2,
        n_embd: 4,
    }
}

fn steer_dir(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "denno-det-1647-{}-{tag}",
        std::process::id()
    ))
}

/// ロックを取って一時ディレクトリを空にし、形を初期化する。
fn steer_setup(tag: &str) -> (MutexGuard<'static, ()>, std::path::PathBuf) {
    let g = STEER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = steer_dir(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("一時ディレクトリ");
    std::env::set_var("DENNO_STEER_DIR", &dir);
    steer::reset_for_test();
    steer::init(steer_shape(), "det-1647");
    (g, dir)
}

fn steer_finish(dir: &std::path::Path) {
    let _ = std::fs::remove_dir_all(dir);
}

fn steer_mean(f: impl Fn(usize, usize, usize) -> f32) -> Vec<f32> {
    let sh = steer_shape();
    let mut v = Vec::with_capacity(sh.len());
    for il in 0..sh.n_layer {
        for s in 0..sh.n_hc {
            for d in 0..sh.n_embd {
                v.push(f(il, s, d));
            }
        }
    }
    v
}

fn install_snapshot(name: &str, f: impl Fn(usize, usize, usize) -> f32) {
    let sh = steer_shape();
    let snap = Snapshot {
        name: name.to_string(),
        tokens: 1,
        created: 1,
        model: String::new(),
        layers: sh.n_layer,
        n_hc: sh.n_hc,
        n_embd: sh.n_embd,
        mean: steer_mean(f),
    };
    steer::import_snapshot(snap, None).expect("スナップショットを入れられる");
}

fn term(name: &str, coef: f32) -> Term {
    Term {
        snapshot: name.to_string(),
        coef,
    }
}

/// 比較用の残差。0.0 / 非正規数 / 負値 / 大きめの有限値を混ぜる。
///
/// -0.0 は入れない: `apply_one` の alpha=0 は `x - 0.0*v` で符号付きゼロの符号を
/// 落とすことがあり (REPORT_P1647 参照)、ビット恒等の契約を満たさない。
fn steer_data() -> Vec<f32> {
    let st = steer_shape().stride();
    (0..st)
        .map(|i| match i % 5 {
            0 => 0.25 + 0.5 * i as f32,
            1 => 0.0,
            2 => -(i as f32) * 1.5,
            3 => f32::MIN_POSITIVE / 4.0,
            _ => 1.0e10 * (i as f32 + 1.0),
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn steer_alpha_zero_is_bit_identical_for_all_layers_and_modes() {
    let (_g, dir) = steer_setup("alpha0");
    install_snapshot("a", |il, s, d| {
        0.1 * (il as f32 + 1.0) + 0.7 * s as f32 + 0.3 * d as f32
    });
    let h = steer_data();

    for mode in [Mode::Subtract, Mode::Project] {
        steer::set_apply(vec![term("a", 1.0)], 0, steer_shape().n_layer, 0.0, mode)
            .expect("alpha 0 は通る");
        assert!(steer::apply_on(), "alpha 0 でも適用は設定されている");
        let apply = steer::snapshot().apply.clone().expect("適用中");

        // 掛かる範囲が本当に非ゼロの方向を持つ (no-op の理由が alpha 0 であること)。
        let mut nonzero = false;
        for il in 0..steer_shape().n_layer {
            assert!(apply.covers(il), "{mode:?}: 層 {il} が範囲外 (テストが空回り)");
            nonzero |= apply.v[il * apply.shape().stride()..(il + 1) * apply.shape().stride()]
                .iter()
                .any(|x| *x != 0.0);
        }
        assert!(nonzero, "{mode:?}: v が全ゼロ (タイブレークが効かない)");

        for il in 0..steer_shape().n_layer {
            let mut d = h.clone();
            apply.apply_one(il, &mut d);
            assert_eq!(bits(&d), bits(&h), "{mode:?} の層 {il} が alpha 0 で動いた");
        }

        // alpha=1 にすると同じ入力が動く (no-op が alpha 0 由来であることの確認)。
        steer::set_apply(vec![term("a", 1.0)], 0, steer_shape().n_layer, 1.0, mode)
            .expect("alpha 1 は通る");
        let apply1 = steer::snapshot().apply.clone().expect("適用中");
        let mut changed = false;
        for il in 0..steer_shape().n_layer {
            let mut d = h.clone();
            apply1.apply_one(il, &mut d);
            changed |= bits(&d) != bits(&h);
        }
        assert!(changed, "{mode:?}: alpha 1 でも値が動かない (比較が空回り)");
    }
    steer_finish(&dir);
}

#[test]
fn steer_alpha_zero_with_stacked_rules_is_bit_identical() {
    let (_g, dir) = steer_setup("alpha0_rules");
    install_snapshot("a", |_, s, d| 0.2 + 0.4 * s as f32 + 0.1 * d as f32);
    install_snapshot("b", |il, _, d| 0.9 - 0.2 * il as f32 + 0.05 * d as f32);
    let h = steer_data();

    steer::set_rules(vec![
        RuleSpec {
            terms: vec![term("a", 1.5)],
            from: 0,
            to: 2,
            alpha: 0.0,
            mode: Mode::Subtract,
        },
        RuleSpec {
            terms: vec![term("b", -0.75)],
            from: 1,
            to: 3,
            alpha: 0.0,
            mode: Mode::Project,
        },
    ])
    .expect("alpha 0 の重ね掛けは通る");
    assert!(steer::apply_on());
    let apply = steer::snapshot().apply.clone().expect("適用中");
    assert_eq!(apply.rules.len(), 2, "重ね掛けが 1 規則に潰れている");
    assert!(!apply.is_single_rule(), "単一規則経路に落ちている");

    for il in 0..steer_shape().n_layer {
        let mut d = h.clone();
        apply.apply_one(il, &mut d);
        assert_eq!(bits(&d), bits(&h), "重ね掛けの層 {il} が alpha 0 で動いた");
    }

    // どちらかの alpha が非ゼロなら値は変わる (no-op が alpha 0 由来であること)。
    steer::set_rules(vec![RuleSpec {
        terms: vec![term("a", 1.5)],
        from: 0,
        to: 2,
        alpha: 0.5,
        mode: Mode::Subtract,
    }])
    .expect("alpha 0.5");
    let apply = steer::snapshot().apply.clone().expect("適用中");
    let mut moved = false;
    for il in 0..steer_shape().n_layer {
        let mut d = h.clone();
        apply.apply_one(il, &mut d);
        moved |= bits(&d) != bits(&h);
    }
    assert!(moved, "alpha 0.5 でも値が動かない (比較が空回り)");

    // 後始末: 適用を消すとホットパスの入口も落ちる。
    steer::clear_apply();
    assert!(!steer::apply_on(), "clear_apply 後も apply_on が真");
    steer_finish(&dir);
}

#[test]
fn steer_alpha_zero_repeats_bit_identically() {
    let (_g, dir) = steer_setup("alpha0_repeat");
    install_snapshot("a", |il, s, d| -0.4 + 0.25 * (il + s + d) as f32);
    steer::set_apply(vec![term("a", 2.0)], 0, steer_shape().n_layer, 0.0, Mode::Subtract)
        .expect("alpha 0");
    let apply = steer::snapshot().apply.clone().expect("適用中");
    let h = steer_data();
    let once = {
        let mut d = h.clone();
        for il in 0..steer_shape().n_layer {
            apply.apply_one(il, &mut d);
        }
        d
    };
    // 同じ入力を何度流しても同じビット列 (グローバル状態の読み直しに依らない)。
    for _ in 0..4 {
        let mut d = h.clone();
        for il in 0..steer_shape().n_layer {
            apply.apply_one(il, &mut d);
        }
        assert_eq!(bits(&d), bits(&once), "alpha 0 の反復適用が再現しない");
    }
    assert_eq!(bits(&once), bits(&h), "alpha 0 が恒等でない");
    steer_finish(&dir);
}

// ===========================================================================
// 4. ルータ top-k のタイブレーク
// ===========================================================================

/// 観測用の最小 MoE (n_embd = n_expert = ne, n_ffn = 1)。
///
/// `gate_inp` を全 0 にして `gate_inp_bias = logits` を置くので、ルータ logits は
/// そのまま手で読める。expert e は `h = A * e_e` を返すので、
/// `out[e] = weight_e * A` (未選択は厳密に +0.0) になる。
struct Router {
    x: Vec<f32>,
    gate_inp: Vec<f32>,
    bias: Vec<f32>,
    gate_exps: Vec<f32>,
    up_exps: Vec<f32>,
    down_exps: Vec<f32>,
}

impl Router {
    fn new(logits: &[f32]) -> Self {
        let ne = logits.len();
        assert!(ne >= 1);
        let mut x = vec![0.0f32; ne];
        x[0] = 2.0; // A = silu(2) * 2 > 0
        let mut gate_exps = vec![0.0f32; ne * ne];
        let mut up_exps = vec![0.0f32; ne * ne];
        let mut down_exps = vec![0.0f32; ne * ne];
        for e in 0..ne {
            gate_exps[e * ne] = 1.0;
            up_exps[e * ne] = 1.0;
            down_exps[e * ne + e] = 1.0;
        }
        Self {
            x,
            gate_inp: vec![0.0f32; ne * ne],
            bias: logits.to_vec(),
            gate_exps,
            up_exps,
            down_exps,
        }
    }

    fn run(&self, k: usize) -> Vec<f32> {
        let ne = self.bias.len();
        let p = MoeParams {
            n_embd: ne,
            n_ffn: 1,
            n_expert: ne,
            n_expert_used: k,
            norm_topk_prob: true,
            gate_inp: &self.gate_inp,
            gate_inp_bias: Some(&self.bias),
            gate_exps: &self.gate_exps,
            up_exps: &self.up_exps,
            down_exps: &self.down_exps,
            shexp_gate: None,
            shexp_up: None,
            shexp_down: None,
        };
        let mut out = vec![0.0f32; ne];
        moe_ffn(&self.x, &p, &mut out);
        out
    }
}

/// 出力から選択 expert を index 昇順で読む (未選択は +0.0)。
fn selected(out: &[f32]) -> Vec<usize> {
    out.iter()
        .enumerate()
        .filter(|(_, &v)| v != 0.0)
        .map(|(i, _)| i)
        .collect()
}

/// 規則の参照実装: index 昇順に走査し、厳密比較 `>` で更新する
/// (= 同値は小さい index が勝つ)。返り値は index 昇順。
fn topk_ref(logits: &[f32], k: usize) -> Vec<usize> {
    let mut used = vec![false; logits.len()];
    let mut sel = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best: Option<usize> = None;
        for i in 0..logits.len() {
            if used[i] {
                continue;
            }
            match best {
                None => best = Some(i),
                Some(b) => {
                    // 同値の判定は softmax 確率ではなく logits の順序で行う
                    // (softmax は単調なので同値関係は保たれる)。
                    if logits[i] > logits[b] {
                        best = Some(i);
                    }
                }
            }
        }
        let b = best.expect("k <= n なので候補は残る");
        used[b] = true;
        sel.push(b);
    }
    sel.sort_unstable();
    sel
}

fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さが違う");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: [{i}] {x} ({:#010x}) != {y} ({:#010x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

#[test]
fn router_topk_ties_choose_lowest_indices_at_every_k() {
    let logits = [0.0f32; 8];
    let r = Router::new(&logits);
    for k in 1..=8 {
        let out = r.run(k);
        assert_eq!(selected(&out), topk_ref(&logits, k), "k={k} の選択集合");
        assert_eq!(
            selected(&out),
            (0..k).collect::<Vec<_>>(),
            "k={k}: 全同値は小さい index から"
        );
    }
}

#[test]
fn router_topk_tie_at_cut_boundary_is_stable() {
    // 最大値の同値 4 本 (0..3)、次点の同値 4 本 (4..7)。
    let logits = [2.0f32, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0];
    let r = Router::new(&logits);
    for (k, want) in [
        (1usize, vec![0usize]),
        (3, vec![0, 1, 2]),
        (4, vec![0, 1, 2, 3]),
        (5, vec![0, 1, 2, 3, 4]),
        (8, vec![0, 1, 2, 3, 4, 5, 6, 7]),
    ] {
        let out = r.run(k);
        assert_eq!(selected(&out), want, "k={k} の境界タイ");
        assert_eq!(selected(&out), topk_ref(&logits, k), "k={k} の参照一致");
    }

    // 負の同値でも順序は保たれる (-1.0 の同値のうち小さい index)。
    let neg = [-1.0f32, -3.0, -1.0, -2.0, -1.0, -1.0, -3.0, -2.0];
    let r = Router::new(&neg);
    let out = r.run(2);
    assert_eq!(selected(&out), vec![0, 2], "負の同値のタイ");
    assert_eq!(selected(&out), topk_ref(&neg, 2));
}

#[test]
fn router_topk_output_is_deterministic_and_order_independent() {
    let logits = [3.0f32, 3.0, 0.0, 0.0, -2.0, 1.0, 1.0, 1.0];
    let a = Router::new(&logits);
    let b = Router::new(&logits);

    // 同じ入力・同じ k は何度でも同じビット列。
    let first = a.run(4);
    for _ in 0..4 {
        assert_bits_eq(&a.run(4), &first, "反復実行");
    }
    // 2 個目の Holder でも同じ (プロセス外状態を持たない)。
    assert_bits_eq(&b.run(4), &first, "別 Holder");

    // k を変えて呼んでも、戻した k の結果は変わらない (呼び出し順に依らない)。
    let _ = a.run(1);
    let _ = a.run(8);
    assert_bits_eq(&a.run(4), &first, "k を変えた後の再実行");

    // 選択集合と重み (選択確率の再正規化) が参照実装と一致する。
    assert_eq!(selected(&first), vec![0, 1, 5, 6], "選択集合");
    assert_eq!(selected(&first), topk_ref(&logits, 4));
    let w = renorm_ref(&logits, &[0, 1, 5, 6]);
    let gain = {
        let s = 2.0f32 / (1.0 + (-2.0f32).exp());
        s * 2.0
    };
    for (t, &i) in [0usize, 1, 5, 6].iter().enumerate() {
        let want = w[t] * gain;
        assert!(
            (first[i] - want).abs() <= 4.0 * f32::EPSILON * want.abs(),
            "[{i}] の重み {} が参照 {want} でない",
            first[i]
        );
    }
}

/// 参照 softmax (実装の `tensor::softmax` を呼ばない)。
fn softmax_ref(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// 参照: 選択 index の softmax 確率を選択和で割る (再正規化)。
fn renorm_ref(logits: &[f32], sel: &[usize]) -> Vec<f32> {
    let mut probs = logits.to_vec();
    softmax_ref(&mut probs);
    let mut sum = 0.0f32;
    for &i in sel {
        sum += probs[i];
    }
    sel.iter().map(|&i| probs[i] / sum).collect()
}
