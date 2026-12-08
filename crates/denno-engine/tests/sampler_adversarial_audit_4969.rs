//! task 4969: 敵対的 CPU 監査 (sampler + logits processor + 拘束デコードの合成)。
//!
//! 対象 (このツリーの実体):
//! - `denno_engine::sampler` … temperature / top-k / top-p / repetition /
//!   frequency / presence / no_repeat_ngram / logit_bias。
//! - `min_p` は **`Sampler` のパラメータではない**。engine 内で `min_p` を持つのは
//!   `spec_ngram::offer_draft` (draft 受理ゲート) だけなので、そこを監査する
//!   (`denno-server` は未宣言キーとして無視する — 本ファイルの対象外)。
//! - 拘束 (grammar) マスクは `toolmask::ToolMask` (pub(crate))。公開経路の
//!   `Engine::begin_chat_with_tools(.., constraint, ..)` 経由で合成を監査する。
//!
//! 契約: 不正/極端なパラメータや退化 logits で **パニックしない・範囲外 token id を
//! 返さない・有限最大が存在するとき NaN を選ばない**。固定 seed で完全決定論。
//! CPU のみ・外部モデル無し。乱数 logits はローカル LCG で決定的に生成する。

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_logit_bias, apply_no_repeat_ngram, apply_repetition_penalty,
    argmax_first, context_counts, AntiRepetition, FreqPresencePenalty, Sampler, MAX_BIAS_LOGIT,
};
use denno_engine::spec_ngram::{offer_draft, NgramIndex};
use denno_engine::testutil::{tool_script_engine, TOOL_VOCAB};
use denno_engine::{ChatMessage, GenParams, ToolConstraint};

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn sampler(
    temp: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
) -> Sampler {
    Sampler::new(temp, top_k, top_p, seed)
}

fn draws(s: &mut Sampler, logits: &[f32], n: usize) -> Vec<usize> {
    (0..n).map(|_| s.sample(logits)).collect()
}

fn assert_in_range(seq: &[usize], vocab: usize) {
    for &t in seq {
        assert!(t < vocab, "範囲外の token id {t} (vocab {vocab})");
    }
}

/// 素直な比較鎖 argmax (最初の最大・NaN は無視)。
fn naive_argmax(logits: &[f32]) -> usize {
    if logits.is_empty() {
        return 0;
    }
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

fn bits_of(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 決定的な擬似乱数 (LCG)。外部依存なし。
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0) * 8.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

/// 監査で使う (temperature, top_k, top_p) の全組み合わせ。
fn mode_sweep() -> Vec<(Option<f32>, Option<usize>, Option<f32>)> {
    vec![
        (Some(0.0), None, None),             // greedy
        (Some(-1.0), None, None),            // greedy (負温度)
        (Some(f32::NAN), None, None),        // greedy (NaN 温度)
        (Some(1.0), None, None),             // plain
        (Some(0.7), Some(3), None),          // top-k
        (Some(0.9), None, Some(0.9)),        // top-p
        (Some(0.8), Some(4), Some(0.95)),    // top-k + top-p
        (Some(1.0), Some(usize::MAX), None), // top-k を語彙長へクランプ
        (Some(1.0), None, Some(f32::NAN)),   // top-p NaN
    ]
}

// ---------------------------------------------------------------------------
// 1. 数値境界: 空 / 語彙 1 / 非有限 / 極大
// ---------------------------------------------------------------------------

#[test]
fn empty_and_singleton_logits_never_panic() {
    for (t, k, p) in mode_sweep() {
        let mut s = sampler(t, k, p, Some(1));
        for _ in 0..4 {
            assert_eq!(s.sample(&[]), 0, "空 logits は 0 を返す");
        }
    }
    for x in [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ] {
        for (t, k, p) in mode_sweep() {
            let mut s = sampler(t, k, p, Some(7));
            for _ in 0..4 {
                assert_eq!(s.sample(&[x]), 0, "語彙 1 logit {x} は 0 を返す");
            }
        }
    }
}

#[test]
fn nonfinite_logits_are_in_range_and_seeded_deterministic() {
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all_neg_inf", vec![f32::NEG_INFINITY; 8]),
        ("all_pos_inf", vec![f32::INFINITY; 8]),
        ("all_nan", vec![f32::NAN; 8]),
        (
            "mixed",
            vec![
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                5.0,
                f32::NAN,
                -3.0,
                f32::INFINITY,
                0.0,
            ],
        ),
        (
            "extreme_magnitude",
            vec![1e38, -1e38, 1e-38, -1e-38, 0.0, 1e38, -1e38, 1.0],
        ),
    ];
    for (name, logits) in &cases {
        for (t, k, p) in mode_sweep() {
            let mut a = sampler(t, k, p, Some(13));
            let mut b = sampler(t, k, p, Some(13));
            let sa = draws(&mut a, logits, 32);
            let sb = draws(&mut b, logits, 32);
            assert_eq!(sa, sb, "非決定: {name} t={t:?} k={k:?} p={p:?}");
            assert_in_range(&sa, logits.len());
        }
    }
    // 全 +inf は全モードで先頭 index (同点は最小 id) に収束。
    let all_inf = vec![f32::INFINITY; 6];
    for (t, k, p) in mode_sweep() {
        let mut s = sampler(t, k, p, Some(3));
        let seq = draws(&mut s, &all_inf, 8);
        assert!(
            seq.iter().all(|&i| i == 0),
            "全 +inf は index 0: t={t:?} k={k:?} p={p:?} got {seq:?}"
        );
    }
}

#[test]
fn nan_never_selected_when_finite_max_exists() {
    // 有限の強いピーク (index 5) の周囲に NaN / ±inf を散らす (+inf は無し)。
    let mut logits = vec![f32::NAN, f32::NEG_INFINITY, 0.0, 2.0, f32::NAN, 200.0, 0.0];
    logits[0] = f32::NAN;
    let nan_pos: Vec<usize> = logits
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_nan())
        .map(|(i, _)| i)
        .collect();
    for (t, k, p) in mode_sweep() {
        if matches!(t, Some(v) if v.is_nan() || v <= 0.0) {
            continue; // greedy 系は下で個別に確認
        }
        let mut s = sampler(t, k, p, Some(22));
        let seq = draws(&mut s, &logits, 64);
        assert_in_range(&seq, logits.len());
        assert!(
            !seq.iter().any(|i| nan_pos.contains(i)),
            "NaN token が選ばれた: t={t:?} k={k:?} p={p:?} seq={seq:?}"
        );
        assert!(
            seq.iter().all(|&i| i == 5),
            "有限最大が NaN に負けた: t={t:?} k={k:?} p={p:?} seq={seq:?}"
        );
    }
    let mut g = sampler(Some(0.0), None, None, Some(1));
    assert_eq!(g.sample(&logits), 5);
    assert_eq!(argmax_first(&logits), 5);
}

// ---------------------------------------------------------------------------
// 2. 極端なパラメータ
// ---------------------------------------------------------------------------

#[test]
fn temperature_extremes_bounded_and_deterministic() {
    let logits = [0.5f32, 4.0, -2.0, 1.0, -1e30, 1e30];
    let want = naive_argmax(&logits);
    // 貪欲系 (<= 0 と NaN) は全モードで素直な argmax と一致。
    for t in [0.0f32, -0.0, -1.0, f32::NAN, f32::NEG_INFINITY] {
        for k in [None, Some(1usize), Some(usize::MAX)] {
            for p in [None, Some(0.5f32)] {
                let mut s = sampler(Some(t), k, p, Some(5));
                for _ in 0..8 {
                    assert_eq!(
                        s.sample(&logits),
                        want,
                        "温度 {t} が貪欲でない: k={k:?} p={p:?}"
                    );
                }
            }
        }
    }
    // 正の極端温度: パニックせず・範囲内・seed 決定論。
    for t in [
        f32::MIN_POSITIVE,
        1e-38f32,
        1e38f32,
        f32::MAX,
        f32::INFINITY,
    ] {
        for (k, p) in [
            (None, None),
            (Some(1usize), None),
            (Some(usize::MAX), None),
            (None, Some(0.0f32)),
            (None, Some(1.0f32)),
            (Some(3), Some(0.9f32)),
        ] {
            let mut a = sampler(Some(t), k, p, Some(31));
            let mut b = sampler(Some(t), k, p, Some(31));
            let sa = draws(&mut a, &logits, 32);
            let sb = draws(&mut b, &logits, 32);
            assert_eq!(sa, sb, "温度 {t} が非決定");
            assert_in_range(&sa, logits.len());
        }
    }
    // 極小正温度は生 argmax (1e30) に集中する (scaled が +inf に飽和しても)。
    for k in [None, Some(1usize), Some(6), Some(usize::MAX)] {
        let mut s = sampler(Some(f32::MIN_POSITIVE), k, None, Some(2));
        for _ in 0..16 {
            assert_eq!(
                s.sample(&logits),
                want,
                "極小温度が argmax を落とした k={k:?}"
            );
        }
    }
}

#[test]
fn top_k_extremes_bounded_and_preserve_argmax() {
    let mut lcg = Lcg::new(0x4969_0001);
    let logits = lcg.vec(257);
    let want = naive_argmax(&logits);
    // k = 0 は 1 に正規化、k = 1 は top-1。どちらも argmax。
    for k in [0usize, 1] {
        for t in [1.0f32, 0.5, 3.0] {
            let mut s = sampler(Some(t), Some(k), None, Some(41));
            for _ in 0..16 {
                assert_eq!(
                    s.sample(&logits),
                    want,
                    "top_k={k} t={t} が argmax を落とした"
                );
            }
        }
    }
    // k = 語彙長 / usize::MAX は全語彙へクランプ。決定論・範囲内。
    for k in [logits.len(), usize::MAX] {
        let mut a = sampler(Some(1.0), Some(k), None, Some(41));
        let mut b = sampler(Some(1.0), Some(k), None, Some(41));
        let sa = draws(&mut a, &logits, 64);
        let sb = draws(&mut b, &logits, 64);
        assert_eq!(sa, sb, "top_k={k} が非決定");
        assert_in_range(&sa, logits.len());
    }
    // 敵対 logits + 極端 k でパニックせず NaN を選ばない。
    let nasty = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        0.0,
        f32::NAN,
        -1.0,
        f32::MAX,
        f32::MIN,
    ];
    for k in [0usize, 1, nasty.len(), usize::MAX] {
        let mut s = sampler(Some(1.0), Some(k), None, Some(3));
        let seq = draws(&mut s, &nasty, 32);
        assert_in_range(&seq, nasty.len());
        assert!(!seq.iter().any(|&i| nasty[i].is_nan()));
    }
}

#[test]
fn top_p_extremes_bounded_and_preserve_argmax() {
    let mut lcg = Lcg::new(0x4969_0002);
    let logits = lcg.vec(64);
    let want = naive_argmax(&logits);
    // p <= 0 は top-1 のみ (argmax)。
    for p in [0.0f32, -0.5, f32::NEG_INFINITY] {
        for t in [1.0f32, 0.5] {
            let mut s = sampler(Some(t), None, Some(p), Some(51));
            for _ in 0..16 {
                assert_eq!(
                    s.sample(&logits),
                    want,
                    "top_p={p} t={t} が argmax を落とした"
                );
            }
        }
    }
    // p = 1 / 2 / NaN / +inf: パニックせず・範囲内・決定論。argmax は支持集合に残る。
    for p in [1.0f32, 2.0, f32::NAN, f32::INFINITY] {
        let mut a = sampler(Some(1.0), None, Some(p), Some(51));
        let mut b = sampler(Some(1.0), None, Some(p), Some(51));
        let sa = draws(&mut a, &logits, 64);
        let sb = draws(&mut b, &logits, 64);
        assert_eq!(sa, sb, "top_p={p} が非決定");
        assert_in_range(&sa, logits.len());
        assert!(sa.contains(&want), "top_p={p} が argmax を落とした");
    }
    // 大語彙 (> TOP_P_SUBSET) は部分集合経路 + フォールバックを通る。
    let big = Lcg::new(0x4969_0003).vec(5000);
    let big_want = naive_argmax(&big);
    for p in [0.0f32, 0.5, 1.0, -0.5, f32::NAN] {
        let mut a = sampler(Some(1.0), None, Some(p), Some(52));
        let mut b = sampler(Some(1.0), None, Some(p), Some(52));
        let sa = draws(&mut a, &big, 32);
        let sb = draws(&mut b, &big, 32);
        assert_eq!(sa, sb, "top_p={p} 大語彙が非決定");
        assert_in_range(&sa, big.len());
        if p <= 0.0 {
            assert!(
                sa.iter().all(|&i| i == big_want),
                "top_p={p} 大語彙が argmax を落とした"
            );
        }
    }
    // 敵対的な大語彙 (NaN / ±inf 混入)。
    let mut nasty = Lcg::new(0x4969_0004).vec(3000);
    nasty[0] = f32::NAN;
    nasty[1500] = f32::INFINITY;
    nasty[2999] = f32::NEG_INFINITY;
    for p in [0.0f32, 0.9, 1.0, f32::NAN] {
        let mut s = sampler(Some(1.0), None, Some(p), Some(53));
        let seq = draws(&mut s, &nasty, 16);
        assert_in_range(&seq, nasty.len());
        assert!(!seq.iter().any(|&i| nasty[i].is_nan()));
    }
}

// ---------------------------------------------------------------------------
// 3. min_p (engine 内で唯一の min_p 経路 = spec_ngram::offer_draft)
// ---------------------------------------------------------------------------

fn draft_index() -> NgramIndex {
    let mut idx = NgramIndex::new(3, 128, 8, 4);
    idx.feed(&[1, 2, 3, 4, 1, 2, 3, 4]);
    idx
}

#[test]
fn min_p_boundaries_through_offer_draft() {
    let idx = draft_index();
    // logits index 4 が draft token。中程度の確率を与える。
    let logits = [0.0f32, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(offer_draft(&idx, &[1, 2], 3, 2, &logits, 0.0), vec![4]);
    // min_p <= 0 はゲート無効。
    for min_p in [0.0f32, -1.0, f32::NEG_INFINITY] {
        assert_eq!(
            offer_draft(&idx, &[1, 2], 3, 2, &logits, min_p),
            vec![4],
            "min_p={min_p} は絞らない"
        );
    }
    // min_p = 1.0 は確率 < 1 を除外、+inf は常に除外。
    for min_p in [1.0f32, f32::INFINITY] {
        assert!(
            offer_draft(&idx, &[1, 2], 3, 2, &logits, min_p).is_empty(),
            "min_p={min_p} は絞る"
        );
    }
    // NaN min_p は比較が false = no-op。パニックしない。
    assert_eq!(
        offer_draft(&idx, &[1, 2], 3, 2, &logits, f32::NAN),
        vec![4],
        "NaN min_p は no-op"
    );
    // 退化 logits: パニックせず、結果は draft の部分集合。
    for bad in [
        vec![],
        vec![f32::NAN; 8],
        vec![f32::NEG_INFINITY; 8],
        vec![f32::INFINITY; 8],
    ] {
        for min_p in [0.0f32, 1e-30, 1.0, f32::NAN, f32::INFINITY] {
            let got = offer_draft(&idx, &[1, 2], 3, 2, &bad, min_p);
            assert!(
                got.is_empty() || got == vec![4],
                "退化 logits が {got:?} を返した (min_p={min_p})"
            );
        }
    }
    // draft token id が語彙外: 添字せずゲートを飛ばす。
    let short = [0.0f32, 0.0, 0.0, 0.0];
    assert_eq!(offer_draft(&idx, &[1, 2], 3, 2, &short, 1.0), vec![4]);
    // draft 空 (n-gram 不一致) は min_p に関係なく空。
    assert!(offer_draft(&idx, &[99], 98, 2, &logits, 1.0).is_empty());
}

// ---------------------------------------------------------------------------
// 4. ペナルティ (repetition / frequency / presence / ngram) の極端係数
// ---------------------------------------------------------------------------

#[test]
fn repetition_penalty_extremes_and_oob_history() {
    let base: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e30,
        -1e30,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    // 非正 / 非有限係数はビット完全 no-op。
    for penalty in [
        0.0f32,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let mut x = base.clone();
        apply_repetition_penalty(&mut x, &[0, 2, 4, 8, 9, 10], penalty);
        assert_eq!(
            bits_of(&x),
            bits_of(&base),
            "penalty={penalty} は no-op のはず"
        );
    }
    // 語彙外 id (vocab, u32::MAX) は無視。
    let mut a = base.clone();
    apply_repetition_penalty(&mut a, &[base.len() as u32, u32::MAX], 2.0);
    assert_eq!(bits_of(&a), bits_of(&base));
    // 極端な正有限係数は有限入力に NaN を入れず、±inf 入力は ±inf のまま。
    for penalty in [f32::MIN_POSITIVE, 1e-30f32, f32::MAX, 1e30f32] {
        let mut y = base.clone();
        apply_repetition_penalty(&mut y, &(0..base.len() as u32).collect::<Vec<_>>(), penalty);
        assert!(
            y.iter()
                .zip(base.iter())
                .all(|(a, b)| b.is_nan() || !a.is_nan()),
            "penalty={penalty} が NaN を導入: {y:?}"
        );
        assert_eq!(y[8], f32::INFINITY);
        assert_eq!(y[9], f32::NEG_INFINITY);
    }
    // 重複 id は 1 回だけ適用 (set セマンティクス)。
    let mut once = vec![4.0f32, 1.0, -2.0];
    apply_repetition_penalty(&mut once, &[0], 2.0);
    let mut dup = vec![4.0f32, 1.0, -2.0];
    apply_repetition_penalty(&mut dup, &[0, 0, 0, 0], 2.0);
    assert_eq!(bits_of(&once), bits_of(&dup));
}

#[test]
fn freq_presence_extremes_and_oob_history() {
    let base: Vec<f32> = vec![
        1.0,
        -1.0,
        0.0,
        1e30,
        -1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    // 両方 0 (と -0.0) はビット完全 no-op。
    for p in [
        FreqPresencePenalty {
            frequency: 0.0,
            presence: 0.0,
        },
        FreqPresencePenalty {
            frequency: -0.0,
            presence: -0.0,
        },
    ] {
        let counts = context_counts(&[0, 0, 1, 2, 2, 2], base.len());
        let mut x = base.clone();
        apply_freq_presence_penalty(&mut x, &counts, &p);
        assert_eq!(bits_of(&x), bits_of(&base));
    }
    // 非有限係数は 0 に落ち、両方落ちれば no-op。
    for p in [
        FreqPresencePenalty {
            frequency: f32::NAN,
            presence: f32::NAN,
        },
        FreqPresencePenalty {
            frequency: f32::INFINITY,
            presence: f32::NEG_INFINITY,
        },
    ] {
        let counts = context_counts(&[0, 0, 1], base.len());
        let mut x = base.clone();
        apply_freq_presence_penalty(&mut x, &counts, &p);
        assert_eq!(bits_of(&x), bits_of(&base), "非有限ペアが no-op でない");
    }
    // 重複は frequency で回数分、presence で 1 回。
    let ctx = [0u32, 0, 0, 1];
    let counts = context_counts(&ctx, base.len());
    assert_eq!(counts[0], 3);
    assert_eq!(counts[1], 1);
    let mut x = base.clone();
    apply_freq_presence_penalty(
        &mut x,
        &counts,
        &FreqPresencePenalty {
            frequency: 0.5,
            presence: 0.25,
        },
    );
    assert_eq!(x[0], 1.0 - (0.5 * 3.0 + 0.25));
    assert_eq!(x[1], -1.0 - (0.5 + 0.25));
    // 語彙外 id は無視、counts 長は logits にクランプ。
    let oob_counts = context_counts(&[base.len() as u32, u32::MAX], base.len());
    assert!(oob_counts.iter().all(|&c| c == 0));
    // 極端な有限係数は NaN を作らず、±inf 入力は ±inf のまま (task 4639)。
    for p in [
        FreqPresencePenalty {
            frequency: f32::MAX,
            presence: 0.0,
        },
        FreqPresencePenalty {
            frequency: -f32::MAX,
            presence: f32::MAX,
        },
        FreqPresencePenalty {
            frequency: -1.0,
            presence: 1e30,
        },
        FreqPresencePenalty {
            frequency: 1e9,
            presence: 1e9,
        },
    ] {
        let counts = vec![2u32; base.len()];
        let mut z = base.clone();
        apply_freq_presence_penalty(&mut z, &counts, &p);
        assert!(
            !z.iter().any(|v| v.is_nan()),
            "freq/presence {p:?} が NaN を導入: {z:?}"
        );
        assert_eq!(z[5], f32::INFINITY, "+inf 入力は +inf のまま");
        assert_eq!(z[6], f32::NEG_INFINITY, "-inf 入力は -inf のまま");
    }
}

#[test]
fn no_repeat_ngram_extreme_n_and_oob_context() {
    let base = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    // n <= 1 と n > 文脈長 は no-op。
    for n in [0usize, 1, base.len() + 1, usize::MAX] {
        let mut x = base.clone();
        apply_no_repeat_ngram(&mut x, &[0, 1, 2, 3], n);
        assert_eq!(bits_of(&x), bits_of(&base), "n={n} は no-op のはず");
    }
    // 語彙外 id は無視 (OOB 書き込みしない)。
    let mut x = base.clone();
    apply_no_repeat_ngram(&mut x, &[0, 1, 0, 99, u32::MAX], 2);
    assert_eq!(bits_of(&x), bits_of(&base));
    // 実際の 2-gram ban は続き token にだけ -inf を書く。
    let mut y = base.clone();
    apply_no_repeat_ngram(&mut y, &[0, 1, 0, 1], 2);
    assert_eq!(y[0], f32::NEG_INFINITY);
    assert_eq!(y[1], base[1]);
    assert_eq!(y[2], base[2]);
}

// ---------------------------------------------------------------------------
// 5. logit_bias 境界
// ---------------------------------------------------------------------------

#[test]
fn logit_bias_oob_and_nonfinite_values() {
    let base = vec![1.0f32, -1.0, 0.0, 5.0];
    // 範囲外 id は無視され、適用件数にも数えない。
    let mut x = base.clone();
    let applied = apply_logit_bias(
        &mut x,
        &[
            (base.len(), 100.0),
            (usize::MAX, 100.0),
            (u32::MAX as usize, 100.0),
        ],
    );
    assert_eq!(applied, 0);
    assert_eq!(bits_of(&x), bits_of(&base));
    // NaN / ±inf の bias 値は無視。
    let mut y = base.clone();
    let applied = apply_logit_bias(
        &mut y,
        &[(0, f32::NAN), (1, f32::INFINITY), (2, f32::NEG_INFINITY)],
    );
    assert_eq!(applied, 0);
    assert_eq!(bits_of(&y), bits_of(&base));
    // 有限 bias は適用され、重複は累積。
    let mut z = base.clone();
    assert_eq!(
        apply_logit_bias(&mut z, &[(0, 1.0), (0, 1.0), (3, -2.0)]),
        3
    );
    assert_eq!(z[0], 3.0);
    assert_eq!(z[3], 3.0);
    // 極大有限値は MAX_BIAS_LOGIT にクランプされ有限のまま。
    let mut w = vec![f32::MAX, f32::MIN, 0.0];
    apply_logit_bias(&mut w, &[(0, f32::MAX), (1, f32::MIN), (2, f32::MAX)]);
    assert!(w.iter().all(|v| v.is_finite()));
    assert_eq!(w[0], MAX_BIAS_LOGIT);
    assert_eq!(w[1], -MAX_BIAS_LOGIT);
    assert_eq!(w[2], MAX_BIAS_LOGIT);
    // NaN 入力 logit + 有限 bias は 0.0 に倒れる (NaN を残さない)。
    let mut n = vec![f32::NAN, f32::NAN];
    apply_logit_bias(&mut n, &[(0, 1.0), (1, 0.0)]);
    assert_eq!(n[0], 0.0);
    assert_eq!(n[1], 0.0);
    // ±inf 入力 logit は有限境界へクランプ。
    let mut i = vec![f32::INFINITY, f32::NEG_INFINITY];
    apply_logit_bias(&mut i, &[(0, 1.0), (1, -1.0)]);
    assert_eq!(i[0], MAX_BIAS_LOGIT);
    assert_eq!(i[1], -MAX_BIAS_LOGIT);
}

#[test]
fn logit_bias_empty_is_bit_identical_noop() {
    let base: Vec<f32> = vec![0.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.5];
    let mut x = base.clone();
    assert_eq!(apply_logit_bias(&mut x, &[]), 0);
    assert_eq!(bits_of(&x), bits_of(&base));
}

// ---------------------------------------------------------------------------
// 6. 合成経路 (bias + ペナルティ + 拘束マスク) と決定論
// ---------------------------------------------------------------------------

#[test]
fn bias_then_penalty_then_grammar_mask_never_bypasses_bans() {
    // 安全な適用順 (bias → penalty → grammar mask) を公開ヘルパで再現する。
    // 拘束マスクは「禁止 token を -inf」にする最後の処理。logit_bias が
    // 禁止 token に巨大な正バイアスを足しても、最後のマスクが -inf に潰すので
    // 禁止 token はサンプルされない (bypass しない) ことを固定する。
    let banned = 2usize; // grammar が禁止する token
    let allowed = 1usize; // grammar が許可する唯一の token
    let logits0 = vec![0.0f32, 0.5, 0.0, -1.0];
    let bias = [(banned, 1e30f32), (allowed, 0.0)];
    let anti = AntiRepetition {
        repetition_penalty: Some(1.5),
        frequency_penalty: Some(0.3),
        presence_penalty: Some(0.2),
        no_repeat_ngram_size: Some(2),
    };
    let ctx = [0u32, 3, 0, 3];
    for (t, k, p) in mode_sweep() {
        let mut logits = logits0.clone();
        // 1) logit_bias (禁止 token を巨大に押し上げる)
        apply_logit_bias(&mut logits, &bias);
        // 2) 反復抑止
        anti.apply(&mut logits, &ctx);
        // 3) 拘束マスク (banned を -inf、allowed はそのまま)
        for (i, l) in logits.iter_mut().enumerate() {
            if i != allowed {
                *l = f32::NEG_INFINITY;
            }
        }
        let mut s = sampler(t, k, p, Some(88));
        let seq = draws(&mut s, &logits, 32);
        assert_in_range(&seq, logits.len());
        assert!(
            seq.iter().all(|&i| i == allowed),
            "拘束バイパス: t={t:?} k={k:?} p={p:?} seq={seq:?}"
        );
    }
}

#[test]
fn anti_repetition_chain_nan_free_for_finite_inputs() {
    let finite: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, 1e30, -1e30, 3.5, -2.5];
    let ctx: Vec<u32> = vec![0, 1, 1, 2, 7, 7, 7, 99, u32::MAX];
    let values = [
        None,
        Some(0.0f32),
        Some(-1.0),
        Some(f32::NAN),
        Some(f32::INFINITY),
        Some(f32::NEG_INFINITY),
        Some(1.0),
        Some(1e9),
        Some(f32::MIN_POSITIVE),
        Some(f32::MAX),
        Some(-f32::MAX),
    ];
    let ngrams = [None, Some(0usize), Some(1), Some(2), Some(usize::MAX)];
    for &rep in &values {
        for &freq in &values {
            for &pres in &values {
                for &n in &ngrams {
                    let anti = AntiRepetition {
                        repetition_penalty: rep,
                        frequency_penalty: freq,
                        presence_penalty: pres,
                        no_repeat_ngram_size: n,
                    };
                    let mut logits = finite.clone();
                    anti.apply(&mut logits, &ctx);
                    assert!(!logits.iter().any(|v| v.is_nan()), "NaN 導入: {anti:?}");
                    let mut s = sampler(Some(0.8), Some(4), Some(0.95), Some(61));
                    assert_in_range(&draws(&mut s, &logits, 4), logits.len());
                }
            }
        }
    }
}

#[test]
fn seeded_determinism_with_composed_processors() {
    let mut lcg = Lcg::new(0x4969_0005);
    let mut logits = lcg.vec(300);
    logits[10] = f32::NAN;
    logits[11] = f32::INFINITY;
    logits[12] = f32::NEG_INFINITY;
    let anti = AntiRepetition {
        repetition_penalty: Some(1.3),
        frequency_penalty: Some(0.2),
        presence_penalty: Some(0.1),
        no_repeat_ngram_size: Some(3),
    };
    let bias = [(5usize, 2.0f32), (6, -1.5), (usize::MAX, 9.0)];
    for (t, k, p) in mode_sweep() {
        let run = |seed: u64| {
            let mut s = sampler(t, k, p, Some(seed));
            let mut out = Vec::new();
            for step in 0..40 {
                let mut l = logits.clone();
                apply_logit_bias(&mut l, &bias);
                if step % 2 == 0 {
                    anti.apply(&mut l, &[1, 2, 3, 1, 2, 3, 10]);
                }
                out.push(s.sample(&l));
            }
            out
        };
        assert_eq!(
            run(99),
            run(99),
            "合成経路が非決定: t={t:?} k={k:?} p={p:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 7. 拘束デコード (grammar mask) とペナルティの合成 — Engine 公開経路
// ---------------------------------------------------------------------------

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// 完全な tool_call block を吐くスクリプト。`name` はモデルが「選ぼうとする」名前。
fn block_script(name: &str) -> Vec<u32> {
    [
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        name,
        ">",
        "city",
        "Tokyo",
        "</parameter>",
        "</function>",
        "</tool_call>",
        "eos",
    ]
    .iter()
    .map(|p| tid(p))
    .collect()
}

/// ScriptModel + tool_tokenizer で begin_chat_with_tools → step まで回す。
fn run_script(
    script: &[u32],
    fallback: u32,
    params: GenParams,
    constraint: Option<&ToolConstraint>,
) -> String {
    let mut e = tool_script_engine("m", None, script.to_vec(), fallback).unwrap();
    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: "t0".into(),
    }];
    let mut sess = e
        .begin_chat_with_tools(None, &msgs, &params, None, constraint, None)
        .unwrap();
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    sess.into_output().text
}

#[test]
fn grammar_mask_holds_under_repetition_penalties() {
    // モデルは指定外ツール名 run_tool をピークに出すが、拘束は get_weather のみ許可。
    // 反復抑止 (repetition/frequency/presence/ngram) を有効にしても、マスクは
    // ペナルティの後に適用されるため禁止名はサンプルされない (= bypass しない)。
    let script = block_script("run_tool");
    let constraint = ToolConstraint {
        names: vec!["get_weather".into()],
    };
    let params = GenParams {
        max_tokens: 40,
        temperature: Some(0.0),
        repetition_penalty: Some(2.0),
        frequency_penalty: Some(1.0),
        presence_penalty: Some(1.0),
        no_repeat_ngram_size: Some(3),
        seed: Some(7),
        ..Default::default()
    };
    let text = run_script(&script, tid("get_weather"), params, Some(&constraint));
    assert!(
        text.contains("<function=get_weather>"),
        "拘束名が出ない: text = {text}"
    );
    assert!(
        !text.contains("run_tool"),
        "禁止名が漏れた (bypass): text = {text}"
    );
}

#[test]
fn grammar_mask_off_still_emits_model_peak() {
    // 拘束なしならモデルのピーク (run_tool) がそのまま出る (上の対照)。
    let script = block_script("run_tool");
    let params = GenParams {
        max_tokens: 40,
        temperature: Some(0.0),
        seed: Some(7),
        ..Default::default()
    };
    let text = run_script(&script, tid("get_weather"), params, None);
    assert!(
        text.contains("<function=run_tool>"),
        "拘束なしでピークが出ない: text = {text}"
    );
}

#[test]
fn grammar_mask_with_degenerate_penalty_coefficients_does_not_panic() {
    // 非有限 / 極端なペナルティ係数でも拘束経路はパニックせず、拘束名を出す。
    let script = block_script("run_tool");
    let constraint = ToolConstraint {
        names: vec!["get_weather".into()],
    };
    for (rep, freq, pres, n) in [
        (
            Some(f32::NAN),
            Some(f32::INFINITY),
            Some(-1.0),
            Some(3usize),
        ),
        (Some(f32::MAX), Some(1e9), Some(1e9), Some(2)),
        (
            Some(-1.0),
            Some(f32::NAN),
            Some(f32::NEG_INFINITY),
            Some(usize::MAX),
        ),
    ] {
        let params = GenParams {
            max_tokens: 40,
            temperature: Some(0.0),
            repetition_penalty: rep,
            frequency_penalty: freq,
            presence_penalty: pres,
            no_repeat_ngram_size: n,
            seed: Some(7),
            ..Default::default()
        };
        let text = run_script(&script, tid("get_weather"), params, Some(&constraint));
        assert!(
            text.contains("<function=get_weather>"),
            "退化係数で拘束名が出ない: {rep:?} {freq:?} {pres:?} n={n:?} text={text}"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. argmax_first 参照一致
// ---------------------------------------------------------------------------

#[test]
fn argmax_first_matches_naive_reference() {
    let mut lcg = Lcg::new(0x4969_0006);
    let mut cases: Vec<Vec<f32>> = vec![
        vec![],
        vec![f32::NAN],
        vec![f32::NEG_INFINITY],
        vec![f32::INFINITY],
        vec![f32::NAN; 7],
        vec![f32::NEG_INFINITY; 7],
        vec![f32::INFINITY; 7],
        vec![f32::NAN, f32::NEG_INFINITY],
        vec![f32::NEG_INFINITY, f32::NAN],
        vec![f32::INFINITY, f32::NAN],
        vec![f32::NAN, f32::INFINITY],
        vec![0.0, -0.0, 0.0],
        vec![-0.0, 0.0, -0.0],
        vec![1.0, 2.0, 2.0, 1.0],
    ];
    for n in [1usize, 2, 7, 8, 9, 16, 33] {
        cases.push(lcg.vec(n));
        let mut ties = vec![3.5f32; n];
        if n > 2 {
            ties[0] = f32::NAN;
            ties[n - 1] = f32::NEG_INFINITY;
        }
        cases.push(ties);
    }
    for case in &cases {
        let want = naive_argmax(case);
        for _ in 0..4 {
            assert_eq!(
                argmax_first(case),
                want,
                "argmax_first が参照と不一致: {case:?}"
            );
        }
    }
}
