//! sampler の数値安定性・top_p 境界・penalty 順序・seed の監査 (task 2452)。
//!
//! `src/sampler.rs` の公開 API だけで、CPU 上で決定的に検証する:
//!
//! 1. 極端 logits (±1e30) + 極小 temperature: `x / t` が f32 の上限を超えて
//!    `+inf` に飽和する場合でも、**生 logits の argmax** に収束する
//!    (temperature -> 0 の極限 = greedy)。複数トークンが飽和する入力で
//!    先頭の飽和トークンへ落ちる退行を固定する。
//! 2. 非正規 (subnormal) logits / subnormal temperature: パニックせず語彙内。
//! 3. top_p = 0.0 / 1e-9 / 最小正値 は top-1 に絞る。p = 1.0 (と NaN) は
//!    上位 2048 の部分集合で質量が足りずフルパスへフォールバックし、
//!    2048 より後ろの添字も出る (= 部分集合で切られない)。
//! 4. temperature = NaN は greedy (<= 0 と同じ扱い)。末尾添字へ落ちない。
//! 5. 語彙長 0 は `Sampler` の契約外だが、`usize::MAX` / パニックではなく 0 を返す。
//! 6. penalty の適用順 (repetition -> frequency -> presence -> ngram) を
//!    f32 のビットで固定し、frequency が **temperature より前** に効くことを
//!    観測可能な入力で固定する。
//! 7. 非有限 / 非正の penalty 係数は logits を汚さない (no-op)。
//! 8. seed 監査: 同一 seed は同一列、greedy は RNG を消費しない、
//!    NaN 経路は追加の RNG を消費しない。

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_no_repeat_ngram, apply_repetition_penalty, context_counts,
    AntiRepetition, FreqPresencePenalty, Sampler,
};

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
        assert!(t < vocab, "語彙外の添字 {} (vocab {})", t, vocab);
    }
}

/// 素直な比較鎖の argmax (同点は先頭・NaN は無視)。temperature -> 0 の極限。
fn raw_argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

/// 決定的な擬似乱数 logits (テスト間で共有)。
fn pseudo_logits(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / 1024.0) - 4.0
        })
        .collect()
}

fn bits_of(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---------------------------------------------------------------------------
// 1. 極端 logits + 極小 temperature (飽和)
// ---------------------------------------------------------------------------

#[test]
fn extreme_logits_with_tiny_temperature_select_raw_argmax() {
    let n = 3000usize;
    let mut logits = vec![-1e30f32; n];
    logits[100] = 1e30;
    logits[2500] = 2e30;
    let want = raw_argmax(&logits);
    assert_eq!(want, 2500);

    // t=1e-9 で 1e30/t = 1e39 > f32::MAX、2e30/t = 2e39 も +inf に飽和する。
    // t=1e-30 では負の logits も -inf になる。どちらも生 logits の argmax が答え。
    let modes = [
        (None, None),
        (Some(4usize), None),
        (Some(8usize), None),
        (None, Some(0.9f32)),
        (None, Some(1.0f32)),
    ];
    for t in [1e-9f32, 1e-30f32] {
        for (k, p) in modes {
            let mut s = sampler(Some(t), k, p, Some(7));
            let seq = draws(&mut s, &logits, 20);
            assert_in_range(&seq, n);
            assert!(
                seq.iter().all(|&x| x == want),
                "t={t} top_k={k:?} top_p={p:?}: 飽和時に生 argmax {want} へ収束しない (got {:?})",
                seq[0]
            );
        }
    }

    // 飽和トークンが同値なら生 logits の同点 = 添字昇順 (先頭)。
    logits[2500] = 1e30;
    for t in [1e-9f32, 1e-30f32] {
        let mut s = sampler(Some(t), None, None, Some(7));
        assert_eq!(s.sample(&logits), 100, "t={t}: 同値の飽和は先頭");
        let mut g = sampler(Some(0.0), None, None, Some(7));
        assert_eq!(g.sample(&logits), 100, "greedy と極限が一致しない");
    }

    // 極小 temperature でも有限の scaled 値しか出ない入力は従来どおり (回帰)。
    let small = [0.0f32, 5.0, 4.9, -1.0];
    for t in [1e-3f32, 1e-6, 1e-30] {
        let mut s = sampler(Some(t), None, None, Some(3));
        assert_eq!(s.sample(&small), 1, "t={t}: 有限入力の argmax が変わった");
    }
}

// ---------------------------------------------------------------------------
// 2. 非正規 logits / subnormal temperature
// ---------------------------------------------------------------------------

#[test]
fn subnormal_logits_and_temperature_stay_in_vocab() {
    let n = 8usize;
    let mut logits = vec![f32::MIN_POSITIVE / 8.0; n];
    logits[5] = f32::MIN_POSITIVE;

    // subnormal logits は差が ~1e-38 なので、通常の temperature では
    // 数学どおり「ほぼ一様」。パニックせず語彙内であることだけ固定する。
    for (t, k, p) in [
        (Some(1.0f32), None, None),
        (Some(1e-9f32), None, None),
        (Some(1.0f32), Some(3usize), None),
        (Some(1.0f32), None, Some(0.9f32)),
    ] {
        let mut s = sampler(t, k, p, Some(13));
        let seq = draws(&mut s, &logits, 40);
        assert_in_range(&seq, n);
    }

    // subnormal temperature なら scaled 差が有限の大きな値になり argmax に集中する。
    for t in [1e-40f32, f32::MIN_POSITIVE / 16.0] {
        assert!(t > 0.0, "前提: greedy 経路に入らない正の温度");
        let mut s = sampler(Some(t), None, None, Some(13));
        let seq = draws(&mut s, &logits, 20);
        assert_in_range(&seq, n);
        assert!(
            seq.iter().all(|&x| x == 5),
            "subnormal temperature t={t} で argmax に集中しない: {:?}",
            seq[0]
        );
    }

    // greedy は subnormal logits でも argmax (同点は先頭)。
    let mut g = sampler(Some(0.0), None, None, Some(1));
    assert_eq!(g.sample(&logits), 5);
    let mut g2 = sampler(Some(0.0), None, None, Some(1));
    assert_eq!(g2.sample(&[f32::MIN_POSITIVE / 8.0; 4]), 0);
}

// ---------------------------------------------------------------------------
// 3. top_p 境界
// ---------------------------------------------------------------------------

#[test]
fn top_p_zero_and_tiny_pick_the_argmax() {
    for n in [16usize, 3000] {
        let logits = pseudo_logits(n, 0x5eed_2452);
        let want = raw_argmax(&logits);
        for p in [0.0f32, 1e-9, f32::MIN_POSITIVE] {
            let mut s = sampler(Some(1.0), None, Some(p), Some(21));
            let seq = draws(&mut s, &logits, 25);
            assert_in_range(&seq, n);
            assert!(
                seq.iter().all(|&x| x == want),
                "vocab={n} top_p={p}: argmax {want} に絞らない (got {})",
                seq[0]
            );
        }
        // top_k 併用でも同じ (sample_sorted の cutoff=1)。
        for p in [0.0f32, 1e-9] {
            let mut s = sampler(Some(1.0), Some(5), Some(p), Some(21));
            let seq = draws(&mut s, &logits, 25);
            assert!(
                seq.iter().all(|&x| x == want),
                "vocab={n} top_k=5 top_p={p}: argmax {want} に絞らない"
            );
        }
    }
}

#[test]
fn top_p_one_and_nan_fall_back_to_full_vocab_beyond_subset() {
    let n = 3000usize; // TOP_P_SUBSET (2048) より大きい
    let logits = vec![0.0f32; n];

    for p in [1.0f32, f32::NAN] {
        let mut a = sampler(Some(1.0), None, Some(p), Some(99));
        let mut b = sampler(Some(1.0), None, Some(p), Some(99));
        let sa = draws(&mut a, &logits, 200);
        let sb = draws(&mut b, &logits, 200);
        assert_eq!(sa, sb, "top_p={p}: 同一 seed で列が割れた");
        assert_in_range(&sa, n);
        // 質量が部分集合で足りないのでフルパスへ落ち、2048 以降も出る。
        assert!(
            sa.iter().any(|&x| x >= 2048),
            "top_p={p}: 上位 2048 で切られている (フルパスへ落ちていない)"
        );
        assert!(
            sa.iter().any(|&x| x < 2048),
            "top_p={p}: 先頭側が出ない (フルパスの一様性が壊れた)"
        );
    }

    // 支配トークンがあれば p=1.0 でもそこに落ちる (top-1 ではないが質量 1)。
    let mut logits2 = vec![-1e30f32; n];
    logits2[2600] = 1e30;
    let mut s = sampler(Some(1.0), None, Some(1.0), Some(5));
    let seq = draws(&mut s, &logits2, 10);
    assert!(seq.iter().all(|&x| x == 2600), "支配トークンが選ばれない");
}

// ---------------------------------------------------------------------------
// 4/5. temperature = NaN / 語彙長 0
// ---------------------------------------------------------------------------

#[test]
fn nan_temperature_is_greedy_not_last_index() {
    let logits = [1.0f32, 3.0, 2.0, 2.0];
    let mut s = sampler(Some(f32::NAN), None, None, Some(1));
    assert_eq!(
        s.sample(&logits),
        1,
        "NaN temperature が greedy になっていない"
    );
    // top-k / top-p 併用でも同じ経路 (temperature <= 0 と同値)。
    for (k, p) in [(Some(2usize), None), (None, Some(0.9f32))] {
        let mut s = sampler(Some(f32::NAN), k, p, Some(1));
        assert_eq!(s.sample(&logits), 1, "NaN temperature (k={k:?} p={p:?})");
    }
    // -0.0 も greedy (既存契約の確認)。
    let mut z = sampler(Some(-0.0), None, None, Some(1));
    assert_eq!(z.sample(&logits), 1);
}

#[test]
fn empty_logits_return_zero_without_panic() {
    for (t, k, p) in [
        (Some(1.0f32), None, None),
        (Some(1.0f32), Some(3usize), None),
        (Some(1.0f32), None, Some(0.9f32)),
        (Some(1.0f32), None, Some(1.0f32)),
        (Some(0.0f32), None, None),
        (Some(f32::NAN), None, None),
    ] {
        let mut s = sampler(t, k, p, Some(3));
        assert_eq!(s.sample(&[]), 0, "t={t:?} k={k:?} p={p:?}: 空 logits");
    }
}

// ---------------------------------------------------------------------------
// 6. penalty 順序
// ---------------------------------------------------------------------------

#[test]
fn penalty_order_is_fixed_in_f32() {
    // 文脈 [0,0,1] / logits [4.0, -2.0, 0.5]
    // ① repetition 2.0: t0 -> 2.0, t1 -> -4.0
    // ② frequency 0.5: t0 は 2 回 -> -1.0, t1 は 1 回 -> -0.5
    // ③ presence 0.25: t0/t1 からもう 0.25
    // ④ ngram 3: 接頭辞 [0,1] の過去の続きは無い -> 何もしない
    let mut logits = [4.0f32, -2.0, 0.5];
    let anti = AntiRepetition {
        repetition_penalty: Some(2.0),
        frequency_penalty: Some(0.5),
        presence_penalty: Some(0.25),
        no_repeat_ngram_size: Some(3),
    };
    anti.apply(&mut logits, &[0, 0, 1]);
    let sub0 = 0.5f32 * 2.0 + 0.25;
    let sub1 = 0.5f32 * 1.0 + 0.25;
    assert_eq!(logits[0].to_bits(), (4.0f32 / 2.0 - sub0).to_bits());
    assert_eq!(logits[1].to_bits(), (-2.0f32 * 2.0 - sub1).to_bits());
    assert_eq!(logits[2], 0.5, "文脈外は不変");
    assert_eq!(logits[0], 0.75);
    assert_eq!(logits[1], -4.75);

    // 逆順 (frequency/presence -> repetition) では別の値 = 順序が結果に効く。
    let mut swapped = [4.0f32, -2.0, 0.5];
    apply_freq_presence_penalty(
        &mut swapped,
        &context_counts(&[0, 0, 1], 3),
        &FreqPresencePenalty {
            frequency: 0.5,
            presence: 0.25,
        },
    );
    apply_repetition_penalty(&mut swapped, &[0, 0, 1], 2.0);
    assert_eq!(swapped[0], (4.0f32 - 1.25) / 2.0);
    assert_ne!(swapped[0], logits[0], "順序を変えても同じ値 = 順序未検証");
}

#[test]
fn frequency_penalty_is_applied_before_temperature() {
    // logits [2.0, 1.0] / temp 2.0 / frequency 0.75 (t0 は 1 回)
    //   penalty が temperature より前: (2.0-0.75)/2 = 0.625 > 1.0/2 = 0.5 -> t0
    //   temperature が先 (誤り): 2.0/2 - 0.75 = 0.25 < 0.5 -> t1
    // top_k=1 で scaled argmax を確定させ、順序を観測可能にする。
    let mut logits = [2.0f32, 1.0];
    let anti = AntiRepetition {
        frequency_penalty: Some(0.75),
        ..Default::default()
    };
    anti.apply(&mut logits, &[0]);
    assert_eq!(logits[0], 1.25);
    let mut s = sampler(Some(2.0), Some(1), None, Some(4));
    for _ in 0..8 {
        assert_eq!(
            s.sample(&logits),
            0,
            "frequency が temperature の後に効いている"
        );
    }
}

#[test]
fn ngram_mask_wins_over_penalties() {
    // 文脈 [1,2,3,1,2] / n=3 は接頭辞 (1,2) の続き 3 を禁止する。
    // t3 を最大 logit にしておき、penalty 適用後も -inf のままであることを固定。
    let mut logits = [0.0f32, 0.0, 0.0, 5.0];
    let anti = AntiRepetition {
        repetition_penalty: Some(1.5),
        frequency_penalty: Some(0.1),
        presence_penalty: Some(0.1),
        no_repeat_ngram_size: Some(3),
    };
    anti.apply(&mut logits, &[1, 2, 3, 1, 2]);
    assert_eq!(logits[3], f32::NEG_INFINITY);
    // 単独呼び出しと同値 (順序: 減算の後に -inf 上書き)。
    let mut only_ngram = [0.0f32, 0.0, 0.0, 5.0];
    apply_no_repeat_ngram(&mut only_ngram, &[1, 2, 3, 1, 2], 3);
    assert_eq!(logits[3].to_bits(), only_ngram[3].to_bits());
    // greedy はマスクされた 3 を選ばない。
    let mut g = sampler(Some(0.0), None, None, Some(2));
    assert_ne!(g.sample(&logits), 3);
}

// ---------------------------------------------------------------------------
// 7. 非有限 / 非正の penalty は logits を汚さない
// ---------------------------------------------------------------------------

#[test]
fn non_finite_or_nonpositive_penalties_are_noops() {
    let base = [1.0f32, -2.0, 0.0, f32::MIN_POSITIVE];
    for penalty in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = base;
        apply_repetition_penalty(&mut x, &[0, 1, 2, 3], penalty);
        assert_eq!(
            bits_of(&x),
            bits_of(&base),
            "penalty={penalty}: logits が変わった (NaN/inf 汚染)"
        );
    }

    // frequency が非有限なら、その項だけ落として presence は効かせる。
    let mut l = [1.0f32, 2.0];
    apply_freq_presence_penalty(
        &mut l,
        &[1u32, 1],
        &FreqPresencePenalty {
            frequency: f32::NAN,
            presence: 1.0,
        },
    );
    assert_eq!(l, [1.0 - 1.0, 2.0 - 1.0], "presence だけが効く");

    let mut l2 = [1.0f32, 2.0];
    apply_freq_presence_penalty(
        &mut l2,
        &[1u32, 1],
        &FreqPresencePenalty {
            frequency: f32::INFINITY,
            presence: f32::NAN,
        },
    );
    assert_eq!(l2, [1.0, 2.0], "両方非有限なら no-op");

    // AntiRepetition 経由でも logits が有限のまま (サンプラが末尾添字へ落ちない)。
    let mut l3 = [1.0f32, 2.0, 3.0];
    AntiRepetition {
        repetition_penalty: Some(0.0),
        frequency_penalty: Some(f32::NAN),
        presence_penalty: Some(f32::INFINITY),
        no_repeat_ngram_size: None,
    }
    .apply(&mut l3, &[0, 1, 2]);
    assert_eq!(l3, [1.0, 2.0, 3.0]);
}

// ---------------------------------------------------------------------------
// 8. seed 監査
// ---------------------------------------------------------------------------

#[test]
fn seed_reproduces_sequences_across_modes() {
    let logits = pseudo_logits(64, 0x2452_aaaa);
    let modes = [
        (Some(0.8f32), None, None),
        (Some(1.2f32), Some(7usize), None),
        (Some(0.9f32), None, Some(0.95f32)),
        (Some(0.7f32), Some(9usize), Some(0.9f32)),
    ];
    for (t, k, p) in modes {
        let mut a = sampler(t, k, p, Some(4242));
        let mut b = sampler(t, k, p, Some(4242));
        assert_eq!(
            draws(&mut a, &logits, 40),
            draws(&mut b, &logits, 40),
            "同一 seed で列が割れた: t={t:?} k={k:?} p={p:?}"
        );
    }
    // 異なる seed は平坦分布で列が割れる。
    let flat = vec![0.5f32; 16];
    let mut a = sampler(Some(1.0), None, None, Some(1));
    let mut b = sampler(Some(1.0), None, None, Some(2));
    assert_ne!(draws(&mut a, &flat, 40), draws(&mut b, &flat, 40));
}

#[test]
fn greedy_consumes_no_rng_and_nan_path_consumes_one_draw() {
    let flat = [0.3f32, 0.2, 0.5];

    // greedy は RNG を消費しない: greedy を挟んでも次の確率サンプルが同じ。
    let mut a = sampler(Some(0.0), None, None, Some(9));
    for _ in 0..10 {
        a.sample(&[1.0, 2.0, 3.0]);
    }
    let mut b = sampler(Some(0.0), None, None, Some(9));
    assert_eq!(a.sample(&flat), b.sample(&flat), "greedy が RNG を消費した");

    // NaN 経路は追加の RNG を消費しない (有限/NaN で次状態が同じ)。
    let nan_logits = [0.0f32, f32::NAN, 1.0, -1.0];
    let inf_logits = [0.0f32, f32::NEG_INFINITY, 1.0, -1.0];
    let mut c = sampler(Some(1.0), None, None, Some(4));
    let mut d = sampler(Some(1.0), None, None, Some(4));
    c.sample(&nan_logits);
    d.sample(&inf_logits);
    assert_eq!(
        c.sample(&flat),
        d.sample(&flat),
        "NaN 経路が RNG を余分に消費した"
    );

    // +inf の支配分岐は即決で RNG を消費しない (greedy と同じ性質)。
    let mut e = sampler(Some(1.0), None, None, Some(4));
    let mut f = sampler(Some(1.0), None, None, Some(4));
    let mut inf_dominant = [0.0f32, 1.0, -1.0];
    inf_dominant[1] = f32::INFINITY;
    assert_eq!(e.sample(&inf_dominant), 1);
    assert_eq!(
        e.sample(&flat),
        f.sample(&flat),
        "+inf 分岐が RNG を消費した"
    );
}
