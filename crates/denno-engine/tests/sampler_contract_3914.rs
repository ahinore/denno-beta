//! Sampler / logits-processor の決定的契約と NaN/Inf 安全性の固定 (task 3914)。
//!
//! 対象は `src/sampler.rs` の公開 API と、`min_p` が唯一存在する
//! `src/spec_ngram.rs::offer_draft`。CPU のみ・seed 固定で決定的に検証する。
//!
//! 固定する契約:
//! 1. greedy (temperature == 0) は同点を「最初の添字」で決め、呼び出しを
//!    繰り返しても同一の添字を返す。
//! 2. temperature > 0 の全経路 (plain / top_k / top_p / top_k+top_p) は
//!    同一 seed + 同一 logits 列で同一のサンプル列を返す。
//! 3. 境界パラメータ (top_k = 0/1/vocab_len/usize::MAX、top_p = 0/1e-9/1.0、
//!    min_p = 0/0.9999/1.0、temperature = 1e-7/100.0、repeat_penalty = 1.0/
//!    >1.0/<1.0) で語彙内の添字だけを返し、panic しない。
//! 4. 病的 logits (全 -inf、NaN/+inf 混入、全同値、1 要素語彙、±1e30) でも
//!    語彙内の添字を返し、panic しない。
//!
//! 注意: `Sampler` 自体に `min_p` は無い (server は JSON として受理するが
//! sampler へは渡らない)。`min_p` の境界は `offer_draft` の draft 受理判定で
//! 検証する (既存 task 3077 の前提と同じ)。

use denno_engine::sampler::{apply_repetition_penalty, Sampler};
use denno_engine::spec_ngram::{offer_draft, NgramIndex};
use std::collections::BTreeSet;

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

/// 生 logits の argmax (最大値の最初の添字。NaN は無視、同点は先頭)。
fn argmax(logits: &[f32]) -> usize {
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

fn distinct(seq: &[usize]) -> BTreeSet<usize> {
    seq.iter().copied().collect()
}

fn assert_in_range(seq: &[usize], vocab: usize) {
    for &t in seq {
        assert!(t < vocab, "語彙外の添字 {} (vocab {})", t, vocab);
    }
}

// ---------------------------------------------------------------------------
// 1. greedy: 同点は最初の添字・反復しても同一
// ---------------------------------------------------------------------------

#[test]
fn greedy_is_deterministic_and_breaks_ties_to_first_index() {
    let cases: [&[f32]; 6] = [
        &[0.1, 3.0, 2.0],
        &[1.0, 2.0, 2.0, 1.0],
        &[5.0, 5.0, 5.0, 5.0],
        &[-1.0, -2.0, -0.5],
        &[0.0, -0.0, 0.0],
        &[2.5],
    ];
    for logits in cases {
        let want = argmax(logits);
        // 同一インスタンスで反復しても、毎回作り直しても同一。
        let mut s = sampler(Some(0.0), None, None, Some(1));
        for _ in 0..32 {
            assert_eq!(s.sample(logits), want, "greedy が argmax を返さない");
        }
        for seed in [None, Some(0), Some(7), Some(u64::MAX)] {
            let mut s = sampler(Some(0.0), Some(4), Some(0.9), seed);
            let seq = draws(&mut s, logits, 16);
            assert!(
                seq.iter().all(|&t| t == want),
                "greedy が seed/filter で変わった: seed={seed:?} -> {:?}",
                distinct(&seq)
            );
        }
    }
}

#[test]
fn greedy_ties_resolve_to_lowest_index_across_all_tie_positions() {
    // 最大値が複数位置にあるとき、常に「最初」の添字が勝つ。
    for n in 1usize..=16 {
        for best in 0..n {
            let mut logits = vec![0.0f32; n];
            logits[best] = 1.0;
            // best より後ろにも同値を置く。
            for v in logits.iter_mut().skip(best) {
                *v = 1.0;
            }
            let mut s = sampler(Some(0.0), None, None, Some(3));
            let seq = draws(&mut s, &logits, 8);
            assert_in_range(&seq, n);
            assert!(
                seq.iter().all(|&t| t == best),
                "同点の先頭 ({best}) が選ばれない: n={n} {:?}",
                distinct(&seq)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. seed 固定の再現性 (temperature > 0 / top_k / top_p / 合成)
// ---------------------------------------------------------------------------

#[test]
fn fixed_seed_reproducibility_across_all_sampling_paths() {
    let logits: Vec<f32> = (0..257)
        .map(|i| ((i * 37) % 101) as f32 * 0.05 - 2.5)
        .collect();
    let configs: [(f32, Option<usize>, Option<f32>); 5] = [
        (0.8, None, None),           // plain
        (1.0, Some(3), None),        // top_k
        (0.9, None, Some(0.9)),      // top_p
        (1.0, Some(17), Some(0.95)), // top_k + top_p
        (1e-7, None, None),          // 極小 temperature
    ];
    for (temp, top_k, top_p) in configs {
        let mut a = sampler(Some(temp), top_k, top_p, Some(1234));
        let mut b = sampler(Some(temp), top_k, top_p, Some(1234));
        let sa = draws(&mut a, &logits, 200);
        let sb = draws(&mut b, &logits, 200);
        assert_in_range(&sa, logits.len());
        assert_eq!(
            sa, sb,
            "同一 seed で列が一致しない: temp={temp} top_k={top_k:?} top_p={top_p:?}"
        );
        // 途中で作り直しても先頭から同一 (RNG 状態が seed だけで決まる)。
        let mut c = sampler(Some(temp), top_k, top_p, Some(1234));
        assert_eq!(sa, draws(&mut c, &logits, 200));
    }
}

#[test]
fn different_seeds_change_the_sampled_sequence() {
    // 再現性の逆方向: seed が違えば列も変わる (固定値への退化検出)。
    let logits = [0.0f32, 0.0, 0.0, 0.0];
    let mut a = sampler(Some(1.0), None, None, Some(1));
    let mut b = sampler(Some(1.0), None, None, Some(2));
    let sa = draws(&mut a, &logits, 64);
    let sb = draws(&mut b, &logits, 64);
    assert_in_range(&sa, logits.len());
    assert_in_range(&sb, logits.len());
    assert_ne!(sa, sb, "seed を変えても列が同一 (seed が効いていない)");
}

// ---------------------------------------------------------------------------
// 3. 境界パラメータ
// ---------------------------------------------------------------------------

#[test]
fn top_k_boundary_values_are_in_range_and_deterministic() {
    let vocab = 7usize;
    let logits = [0.3f32, 4.0, 1.5, -2.0, 3.9, 0.0, 1.0];
    let want = argmax(&logits);
    for top_k in [0usize, 1, vocab, usize::MAX] {
        let mut a = sampler(Some(1.0), Some(top_k), None, Some(11));
        let mut b = sampler(Some(1.0), Some(top_k), None, Some(11));
        let sa = draws(&mut a, &logits, 256);
        assert_in_range(&sa, vocab);
        assert_eq!(sa, draws(&mut b, &logits, 256), "top_k={top_k} が非決定");
        if top_k <= 1 {
            assert!(
                sa.iter().all(|&t| t == want),
                "top_k={top_k} が argmax に絞らない: {:?}",
                distinct(&sa)
            );
        } else {
            assert!(
                distinct(&sa).len() > 1,
                "top_k={top_k} で support が 1 個に潰れた"
            );
        }
    }
}

#[test]
fn top_p_boundary_values_are_in_range_and_deterministic() {
    let vocab = 6usize;
    let logits = [0.3f32, 4.0, 1.5, -2.0, 3.9, 0.0];
    let want = argmax(&logits);
    for top_p in [0.0f32, 1e-9, 1.0] {
        let mut a = sampler(Some(1.0), None, Some(top_p), Some(21));
        let mut b = sampler(Some(1.0), None, Some(top_p), Some(21));
        let sa = draws(&mut a, &logits, 512);
        assert_in_range(&sa, vocab);
        assert_eq!(sa, draws(&mut b, &logits, 512), "top_p={top_p} が非決定");
        if top_p < 0.5 {
            assert!(
                sa.iter().all(|&t| t == want),
                "top_p={top_p} が argmax に絞らない: {:?}",
                distinct(&sa)
            );
        } else {
            assert!(
                distinct(&sa).len() > 1,
                "top_p={top_p} で support が 1 個に潰れた"
            );
        }
    }
}

#[test]
fn top_p_boundary_on_large_vocab_subset_path() {
    // 語彙 > 2048 の部分集合経路でも 0 / 1e-9 / 1.0 が語彙内・決定的。
    let vocab = 3000usize;
    let mut logits = vec![-50.0f32; vocab];
    logits[1234] = 10.0;
    logits[2999] = 9.0;
    for top_p in [0.0f32, 1e-9, 1.0] {
        let mut a = sampler(Some(1.0), None, Some(top_p), Some(31));
        let mut b = sampler(Some(1.0), None, Some(top_p), Some(31));
        let sa = draws(&mut a, &logits, 128);
        assert_in_range(&sa, vocab);
        assert_eq!(sa, draws(&mut b, &logits, 128), "large vocab top_p={top_p}");
    }
}

// min_p は sampler ではなく spec_ngram::offer_draft の draft 受理判定にのみ存在する。
fn draft_fixture() -> (NgramIndex, Vec<u32>) {
    let mut idx = NgramIndex::new(3, 100, 8, 4);
    idx.feed(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]);
    let ctx = vec![1u32, 2, 3, 4, 1, 2, 3];
    (idx, ctx)
}

#[test]
fn min_p_boundary_values_on_offer_draft() {
    let (idx, ctx) = draft_fixture();
    // 全 logits 0 -> draft[0]=1 の確率 1/8 = 0.125。
    let flat = vec![0.0f32; 8];
    let base = offer_draft(&idx, &ctx, 4, 4, &flat, 0.0);
    assert_eq!(base, vec![1, 2, 3], "fixture の draft が想定と違う");

    // 0.0 は無効 (フィルタしない)・0.9999 は落とす・1.0 は p < 1.0 で落とす。
    assert_eq!(offer_draft(&idx, &ctx, 4, 4, &flat, 0.0), base);
    assert!(offer_draft(&idx, &ctx, 4, 4, &flat, 0.9999).is_empty());
    assert!(offer_draft(&idx, &ctx, 4, 4, &flat, 1.0).is_empty());

    // draft[0] の確率を 1.0 にすると min_p=1.0 でも受理される (境界は p < min_p)。
    let mut peaked = vec![f32::NEG_INFINITY; 8];
    peaked[1] = 0.0;
    assert_eq!(offer_draft(&idx, &ctx, 4, 4, &peaked, 0.9999), base);
    assert_eq!(
        offer_draft(&idx, &ctx, 4, 4, &peaked, 1.0),
        base,
        "p == min_p は受理される (p < min_p のみ棄却)"
    );

    // 反復しても同一 (状態を持たない決定論)。
    for _ in 0..8 {
        assert_eq!(
            offer_draft(&idx, &ctx, 4, 4, &flat, 0.5),
            offer_draft(&idx, &ctx, 4, 4, &flat, 0.5)
        );
    }
}

#[test]
fn temperature_extremes_are_in_range_and_deterministic() {
    let vocab = 9usize;
    let logits: Vec<f32> = (0..vocab).map(|i| i as f32 * 0.5 - 2.0).collect();
    for temp in [1e-7f32, 100.0] {
        let mut a = sampler(Some(temp), None, None, Some(5));
        let mut b = sampler(Some(temp), None, None, Some(5));
        let sa = draws(&mut a, &logits, 128);
        assert_in_range(&sa, vocab);
        assert_eq!(sa, draws(&mut b, &logits, 128), "temp={temp} が非決定");
        if temp == 1e-7 {
            // 極小 temperature は実質 greedy (argmax に固定)。
            let want = argmax(&logits);
            assert!(
                sa.iter().all(|&t| t == want),
                "temp=1e-7 が argmax に固定されない: {:?}",
                distinct(&sa)
            );
        }
    }
}

#[test]
fn repeat_penalty_boundary_values() {
    // 1.0 はビット完全 no-op。
    let base = vec![1.0f32, -2.0, 0.0, 4.0];
    let ctx = [0u32, 1, 2, 3];
    let mut x = base.clone();
    apply_repetition_penalty(&mut x, &ctx, 1.0);
    assert_eq!(
        x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        base.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "penalty=1.0 でビットが変わった"
    );

    // >1.0 は既出トークンを抑える (正: /p、負: *p)。
    let mut up = base.clone();
    apply_repetition_penalty(&mut up, &ctx, 2.0);
    assert_eq!(up, vec![0.5, -4.0, 0.0, 2.0]);

    // <1.0 は既出トークンを強調する (正: /0.5=*2、負: *0.5)。
    let mut down = base.clone();
    apply_repetition_penalty(&mut down, &ctx, 0.5);
    assert_eq!(down, vec![2.0, -1.0, 0.0, 8.0]);

    // penalty 適用後の greedy は決定的で、抑えた結果 argmax が動く。
    let logits = [3.0f32, 5.0];
    let mut penalized = logits;
    apply_repetition_penalty(&mut penalized, &[1], 2.0);
    let mut s = sampler(Some(0.0), None, None, Some(1));
    let seq = draws(&mut s, &penalized, 16);
    assert_in_range(&seq, 2);
    assert_eq!(distinct(&seq), [0usize].into_iter().collect());
}

// ---------------------------------------------------------------------------
// 4. 病的 logits: panic せず語彙内の添字を返す
// ---------------------------------------------------------------------------

fn pathological_logits(vocab: usize) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = vec![
        vec![f32::NEG_INFINITY; vocab], // 全 -inf
        vec![f32::NAN; vocab],          // 全 NaN
        vec![2.5; vocab],               // 全同値
        vec![1e30; vocab],              // 全部 +1e30
        vec![-1e30; vocab],             // 全部 -1e30
        vec![f32::INFINITY; vocab],     // 全部 +inf
        (0..vocab)
            .map(|i| if i % 2 == 0 { 1e30 } else { -1e30 })
            .collect(), // ±1e30 交互
        (0..vocab)
            .map(|i| match i % 4 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => (i as f32) * 0.25 - 1.0,
            })
            .collect(), // NaN/+inf/-inf 混在
    ];
    if vocab > 1 {
        let mut one_nan = vec![0.0f32; vocab];
        one_nan[0] = f32::NAN;
        one_nan[vocab - 1] = f32::NEG_INFINITY;
        out.push(one_nan); // NaN が先頭・-inf が末尾 (argmax の境界)
        let mut one_inf = vec![0.0f32; vocab];
        one_inf[vocab / 2] = f32::INFINITY;
        out.push(one_inf);
    }
    out
}

#[test]
fn pathological_logits_never_panic_and_stay_in_range() {
    let vocab = 64usize;
    let temps = [0.0f32, 1e-7, 1.0, 100.0];
    let top_ks: [Option<usize>; 5] = [None, Some(0), Some(1), Some(vocab), Some(usize::MAX)];
    let top_ps: [Option<f32>; 4] = [None, Some(0.0), Some(1e-9), Some(1.0)];
    for (li, logits) in pathological_logits(vocab).iter().enumerate() {
        for &temp in &temps {
            for &top_k in &top_ks {
                for &top_p in &top_ps {
                    let mut a = sampler(Some(temp), top_k, top_p, Some(7));
                    let mut b = sampler(Some(temp), top_k, top_p, Some(7));
                    let sa = draws(&mut a, logits, 16);
                    let sb = draws(&mut b, logits, 16);
                    assert_in_range(&sa, vocab);
                    assert_eq!(
                        sa, sb,
                        "病的 logits が非決定: case={li} temp={temp} top_k={top_k:?} top_p={top_p:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn single_element_vocab_always_returns_zero() {
    for logits in [
        vec![0.0f32],
        vec![f32::NAN],
        vec![f32::NEG_INFINITY],
        vec![f32::INFINITY],
        vec![1e30f32],
        vec![-1e30f32],
    ] {
        for (temp, top_k, top_p) in [
            (0.0f32, None, None),
            (1.0, None, None),
            (1.0, Some(0), None),
            (1.0, Some(usize::MAX), None),
            (1.0, None, Some(0.0)),
            (1.0, None, Some(1.0)),
            (1e-7, Some(1), Some(0.5)),
        ] {
            let mut s = sampler(Some(temp), top_k, top_p, Some(9));
            for _ in 0..8 {
                assert_eq!(
                    s.sample(&logits),
                    0,
                    "1 要素語彙が 0 以外を返した: logits={logits:?} temp={temp}"
                );
            }
        }
    }
}

#[test]
fn randomized_pathological_sweep_never_panics() {
    // LCG で NaN / ±inf / 極端値 / 同値を混ぜた logits を生成し、全経路を掃引する。
    let mut state: u64 = 0x3914_0000_1234_5678;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };
    let temps = [0.0f32, 1e-7, 0.01, 1.0, 100.0];
    for _case in 0..300 {
        let vocab = 1 + (next() % 48) as usize;
        let logits: Vec<f32> = (0..vocab)
            .map(|_| match next() % 8 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => 1e30,
                4 => -1e30,
                5 => 2.0,
                _ => ((next() % 2001) as f32 - 1000.0) * 0.01,
            })
            .collect();
        let temp = temps[(next() % temps.len() as u64) as usize];
        let top_k = match next() % 6 {
            0 => None,
            1 => Some(0),
            2 => Some(1),
            3 => Some(vocab),
            4 => Some(usize::MAX),
            _ => Some((next() % 64) as usize),
        };
        let top_p = match next() % 5 {
            0 => None,
            1 => Some(0.0),
            2 => Some(1e-9),
            3 => Some(1.0),
            _ => Some(((next() % 1001) as f32) * 0.001),
        };
        let mut a = sampler(Some(temp), top_k, top_p, Some(next()));
        let mut b = sampler(Some(temp), top_k, top_p, Some(next()));
        // seed は別だが、それぞれ 2 回作り直して同一列であることを確認する。
        let seed = next();
        let mut c = sampler(Some(temp), top_k, top_p, Some(seed));
        let mut d = sampler(Some(temp), top_k, top_p, Some(seed));
        let sc = draws(&mut c, &logits, 8);
        let sd = draws(&mut d, &logits, 8);
        assert_in_range(&sc, vocab);
        assert_eq!(
            sc, sd,
            "vocab={vocab} temp={temp} top_k={top_k:?} top_p={top_p:?}"
        );
        // 使い捨ての a/b も語彙内に収まること。
        assert_in_range(&draws(&mut a, &logits, 4), vocab);
        assert_in_range(&draws(&mut b, &logits, 4), vocab);
    }
}

#[test]
fn empty_logits_returns_zero_without_panic() {
    // `Sampler` の契約外だが、`n - 1` のアンダーフロー / 添字 panic を防ぐ防御。
    let mut s = sampler(Some(1.0), Some(3), Some(0.9), Some(1));
    assert_eq!(s.sample(&[]), 0);
}

#[test]
fn nan_mixed_top_k_full_vocab_does_not_panic() {
    // 過去に `sort_by` が全順序違反で panic した経路 (NaN 混入 + k == 語彙長)。
    let vocab = 64usize;
    let mut logits = vec![0.5f32; vocab];
    for i in (0..vocab).step_by(3) {
        logits[i] = f32::NAN;
    }
    logits[1] = f32::INFINITY;
    logits[2] = f32::NEG_INFINITY;
    for top_k in [Some(vocab), Some(usize::MAX), Some(0), Some(1)] {
        let mut s = sampler(Some(0.7), top_k, Some(0.9), Some(13));
        let seq = draws(&mut s, &logits, 128);
        assert_in_range(&seq, vocab);
    }
    // greedy でも NaN は無視され、最初の最大値 (+inf) が選ばれる。
    let mut g = sampler(Some(0.0), None, None, Some(13));
    let seq = draws(&mut g, &logits, 8);
    assert_eq!(distinct(&seq), [1usize].into_iter().collect());
}
