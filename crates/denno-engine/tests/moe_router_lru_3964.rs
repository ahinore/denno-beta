//! task 3964: MoE ルータの top-k / 重み正規化と、expert LRU / 抽選追い出し /
//! 起動時人気順プランの CPU 不変条件を固定する。
//!
//! CPU のみ。GPU / 実モデル / 環境変数には触らない。
//!
//! 見るもの:
//! 1. top-k は確率の厳密な降順で、同値は常に小さい expert index が勝つ
//!    (`topk` / `topk_fast` / `topk_scan` が一致)。k = 1..n_expert。
//! 2. 再正規化の重みは有限で和が 1.0 (f32 の丸め内)。±1e30 / 全同値でも同じ。
//! 3. `VramLru` は容量 0 / 1 / 小 / 大で上限を超えず、常駐 ID を重複させない。
//!    同じ key を触り直しても 1 スロットのまま。sample = 64 の抽選経路でも同じ。
//! 4. 人気順プラン (`Profile::plan_ascending`) は決定的で `(層, expert)` を
//!    重複させず、予算の切り方 (0 / 1 本未満 / 全量超) が安定している。

use denno_engine::model::cache_policy::CachePolicy;
use denno_engine::model::exp_stats::{budget_full, fits, Counts};
use denno_engine::model::expert_vram::{LruError, VramLru};
use denno_engine::model::pop_init::Profile;
use denno_engine::model::qwen4exp::router_audit::{
    renorm, sanitize_logits, softmax_rows, topk, topk_fast, topk_scan,
};

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

fn synth(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32) / 1.0e7 - 0.5
        })
        .collect()
}

/// 確率の降順・同値は小さい index、の期待順。
fn expected_order(probs: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx
}

/// 選択結果が k 個・範囲内・重複なし・index 昇順であること。
fn assert_selection(sel: &[usize], n: usize, k: usize, ctx: &str) {
    assert_eq!(sel.len(), k, "{ctx}: 長さ {} != {k}", sel.len());
    let mut seen = vec![false; n];
    for &e in sel {
        assert!(e < n, "{ctx}: index {e} が範囲外 (n={n})");
        assert!(!seen[e], "{ctx}: index {e} が重複: {sel:?}");
        seen[e] = true;
    }
    let mut sorted = sel.to_vec();
    sorted.sort_unstable();
    assert_eq!(sel, &sorted[..], "{ctx}: 出力が index 昇順でない: {sel:?}");
}

/// 人気順プランの「予算内 prefix」。プランは昇順 (末尾が熱い) なので末尾から積む。
fn prefix_within_budget(
    plan: &[(u16, u16)],
    budget_bytes: u64,
    expert_bytes: u64,
) -> Vec<(u16, u16)> {
    if expert_bytes == 0 {
        return Vec::new();
    }
    let fit = (budget_bytes / expert_bytes) as usize;
    let take = fit.min(plan.len());
    plan[plan.len() - take..].to_vec()
}

fn assert_plan_unique(plan: &[(u16, u16)], ctx: &str) {
    let mut s = plan.to_vec();
    s.sort_unstable();
    s.dedup();
    assert_eq!(s.len(), plan.len(), "{ctx}: (層, expert) が重複: {plan:?}");
}

// ---------------------------------------------------------------------------
// 1. top-k 選択
// ---------------------------------------------------------------------------

/// 一意な確率では厳密な降順、同値では小さい index。3 実装が一致する。
#[test]
fn topk_exact_descending_with_tie_break() {
    for &n in &[1usize, 2, 3, 5, 8, 64, 512] {
        let mut probs = synth(n, 0x3964_0000 + n as u64);
        // 一部を同値にしてタイブレークも混ぜる。
        for i in (0..n).step_by(3) {
            probs[i] = 0.25;
        }
        for &k in &[1usize, 2, 3] {
            if k > n {
                continue;
            }
            let want = expected_order(&probs, k);
            let a = topk(&probs, k);
            let b = topk_fast(&probs, k);
            let c = topk_scan(&probs, k);
            assert_selection(&a, n, k, "topk");
            assert_eq!(a, b, "n={n} k={k}: topk と topk_fast が違う");
            assert_eq!(a, c, "n={n} k={k}: topk と topk_scan が違う");
            // 選択された集合が期待集合と一致する。
            let mut got = a.clone();
            got.sort_unstable();
            let mut exp = want.clone();
            exp.sort_unstable();
            assert_eq!(got, exp, "n={n} k={k}: 選択集合が違う");
            // 選択された確率は未選択のどれよりも小さくない。
            for &s in &a {
                for u in 0..n {
                    if !a.contains(&u) {
                        assert!(
                            probs[s] >= probs[u],
                            "n={n} k={k}: 選択 {s} が未選択 {u} より小さい"
                        );
                    }
                }
            }
        }
    }
}

/// 全 expert が同値なら、どの k でも小さい index から k 個。
#[test]
fn topk_all_equal_picks_lowest_indices() {
    for &n in &[1usize, 2, 3, 4, 8, 64] {
        for &v in &[0.0f32, -0.0, 0.25, 1.0, -1.0, 1.0e30, -1.0e30] {
            let probs = vec![v; n];
            for k in 1..=n {
                let want: Vec<usize> = (0..k).collect();
                assert_eq!(topk(&probs, k), want, "n={n} k={k} v={v}");
                assert_eq!(topk_fast(&probs, k), want, "n={n} k={k} v={v}");
                assert_eq!(topk_scan(&probs, k), want, "n={n} k={k} v={v}");
            }
        }
    }
}

/// k = 1 は argmax、k = n_expert は全 expert を 1 回ずつ。
#[test]
fn topk_k_range_one_to_max() {
    let n = 16usize;
    let probs = synth(n, 0x3964_1000);
    // k = 1 は argmax (同値は最小 index)。
    let mut argmax = 0usize;
    for i in 1..n {
        if probs[i] > probs[argmax] {
            argmax = i;
        }
    }
    assert_eq!(topk(&probs, 1), vec![argmax]);
    // k = n は全件を index 昇順。
    let all: Vec<usize> = (0..n).collect();
    assert_eq!(topk(&probs, n), all);
    assert_eq!(topk_fast(&probs, n), all);
    assert_eq!(topk_scan(&probs, n), all);
    // 1..=n のすべてで範囲・重複なし。
    for k in 1..=n {
        assert_selection(&topk(&probs, k), n, k, "range");
    }
}

// ---------------------------------------------------------------------------
// 2. 重み正規化
// ---------------------------------------------------------------------------

/// ±1e30 / 全同値の logits でも softmax + top-k + 再正規化は有限で和が 1。
#[test]
fn weights_are_finite_and_sum_to_one_on_extremes() {
    let n = 8usize;
    let cases: Vec<Vec<f32>> = vec![
        vec![1.0e30, -1.0e30, 1.0e30, -1.0e30, 0.0, 1.0, -1.0, 0.5],
        vec![-1.0e30; 8],
        vec![1.0e30; 8],
        vec![0.0; 8],
        vec![
            1.0e30, 1.0e30, 1.0e30, 1.0e30, -1.0e30, -1.0e30, -1.0e30, -1.0e30,
        ],
    ];
    for mut logits in cases {
        let fixed = sanitize_logits(&mut logits);
        assert_eq!(fixed, 0, "有限 logits を置換した: {logits:?}");
        let mut probs = logits.clone();
        softmax_rows(&mut probs, n, None);
        assert!(
            probs.iter().all(|v| v.is_finite() && *v >= 0.0),
            "softmax が非有限/負: {probs:?}"
        );
        for k in 1..=n {
            let sel = topk(&probs, k);
            assert_selection(&sel, n, k, "extremes");
            let mut w = vec![0f32; k];
            let sum = renorm(&probs, &sel, &mut w);
            assert!(sum.is_finite() && sum > 0.0, "k={k}: 和 {sum}");
            assert!(w.iter().all(|v| v.is_finite()), "k={k}: 重み {w:?}");
            assert!(w.iter().all(|v| *v >= 0.0), "k={k}: 負の重み {w:?}");
            let total: f32 = w.iter().sum();
            assert!(
                (total - 1.0).abs() <= 2.0 * f32::EPSILON,
                "k={k}: 重みの和 {total} (logits={logits:?})"
            );
            // 各重みは probs/sum とビット一致 (丸め順序の固定)。
            for (j, &i) in sel.iter().enumerate() {
                assert_eq!(
                    w[j].to_bits(),
                    (probs[i] / sum).to_bits(),
                    "k={k} j={j}: 重みが probs/sum と違う"
                );
            }
        }
    }
}

/// 非有限 logits は sanitize 後に有限の重みになる (panic しない)。
#[test]
fn sanitized_nonfinite_logits_give_finite_weights() {
    let n = 8usize;
    let mut logits = vec![
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0,
        -2.0,
        0.5,
        f32::NAN,
        3.0,
    ];
    let fixed = sanitize_logits(&mut logits);
    assert_eq!(fixed, 4);
    assert!(logits.iter().all(|v| v.is_finite()));
    let mut probs = logits;
    softmax_rows(&mut probs, n, None);
    let sel = topk(&probs, 3);
    assert_selection(&sel, n, 3, "sanitized");
    let mut w = vec![0f32; 3];
    let sum = renorm(&probs, &sel, &mut w);
    assert!(sum.is_finite() && sum > 0.0);
    assert!(w.iter().all(|v| v.is_finite()));
    let total: f32 = w.iter().sum();
    assert!((total - 1.0).abs() <= 2.0 * f32::EPSILON, "和 {total}");
}

// ---------------------------------------------------------------------------
// 3. expert LRU / 抽選追い出し
// ---------------------------------------------------------------------------

/// 容量 0 は正のバイトを一切載せず、0 バイトは載る (上限を超えない)。
#[test]
fn lru_capacity_zero_rejects_positive_bytes() {
    let mut c: VramLru<u16, u32> = VramLru::new(0);
    assert!(matches!(
        c.make_room(1),
        Err(LruError::TooBig { bytes: 1, cap: 0 })
    ));
    assert_eq!(c.len(), 0);
    assert_eq!(c.used_bytes(), 0);
    assert_eq!(c.stats().oversize, 1);
    // 0 バイトは載る (予算は消費しない)。
    assert!(c.make_room(0).unwrap().is_empty());
    c.insert(7, 0, 70);
    assert_eq!(c.len(), 1);
    assert_eq!(c.used_bytes(), 0);
    // 正のバイトは 0 バイトの常駐を追い出さずに拒否する。
    assert!(c.make_room(1).is_err());
    assert_eq!(c.len(), 1, "TooBig なのに追い出した");
}

/// 容量 1 は常に 1 本だけ。2 本目で必ず 1 本追い出し、上限を超えない。
#[test]
fn lru_capacity_one_keeps_single_slot() {
    let mut c: VramLru<u16, u32> = VramLru::new(1);
    for k in 0..5u16 {
        let ev = c.make_room_for(&k, 1).unwrap();
        assert!(ev.len() <= 1, "容量 1 で {ev:?} 本追い出した");
        c.insert(k, 1, k as u32);
        assert_eq!(c.len(), 1, "k={k}: 常駐が 1 本でない");
        assert!(c.used_bytes() <= c.cap_bytes());
    }
    assert_eq!(c.stats().evictions, 4);
}

/// 同じ key を何度触っても 1 スロットのまま。触った key は追い出されない。
#[test]
fn lru_repeated_touch_same_key_is_one_slot() {
    let mut c: VramLru<u16, u32> = VramLru::new(3 * 10);
    for k in 0..3u16 {
        c.make_room_for(&k, 10).unwrap();
        c.insert(k, 10, k as u32);
    }
    for _ in 0..20 {
        assert_eq!(c.get_mut(&0).copied(), Some(0));
    }
    assert_eq!(c.len(), 3);
    // 4 本目で追い出されるのは最後に触っていない 1。
    let ev = c.make_room_for(&3, 10).unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].0, 1, "触り直した 0 ではなく最古の 1 を追い出す");
    c.insert(3, 10, 3);
    assert_eq!(c.len(), 3);
    assert!(c.peek(&0).is_some(), "触り直した 0 が消えた");
    assert!(c.used_bytes() <= c.cap_bytes());
}

/// 追い出しは常駐 ID を重複させず、容量も超えない (全件走査)。
#[test]
fn lru_scan_eviction_never_duplicates_or_overflows() {
    let cap = 8 * 16;
    let mut c: VramLru<u16, u32> = VramLru::new(cap);
    let mut evicted = Vec::new();
    for k in 0..200u16 {
        let ev = c.make_room_for(&k, 16).unwrap();
        assert!(ev.iter().all(|(key, _)| c.peek(key).is_none()));
        let mut ids: Vec<u16> = ev.iter().map(|(key, _)| *key).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n, "1 回の追い出しで ID が重複: {ev:?}");
        evicted.extend(ids);
        c.insert(k, 16, k as u32);
        assert!(c.used_bytes() <= c.cap_bytes(), "k={k}: 容量超過");
        assert!(c.len() <= 8, "k={k}: 常駐が容量本数を超えた");
    }
    assert_eq!(c.len(), 8);
    assert_eq!(c.stats().evictions, 192);
    // 常駐 ID は一意 (HashMap の鍵なので当然だが、外から見て確認)。
    let mut resident: Vec<u16> = (0..200u16).filter(|k| c.peek(k).is_some()).collect();
    let n = resident.len();
    resident.sort_unstable();
    resident.dedup();
    assert_eq!(resident.len(), n);
    assert_eq!(n, 8);
}

/// sample = 64 の抽選経路でも容量・重複の不変条件は同じ。
#[test]
fn lru_sampled_eviction_keeps_invariants() {
    let cap = 100usize; // 1 本 1 バイト x 100 本
    let mut c: VramLru<u16, u32> = VramLru::with_policy_sample(cap, CachePolicy::Lru, 64);
    assert_eq!(c.victim_sample(), 64);
    for k in 0..500u16 {
        let ev = c.make_room_for(&k, 1).unwrap();
        assert!(ev.len() <= 1, "k={k}: 1 回で {ev:?} 本追い出した");
        if let Some((victim, _)) = ev.first() {
            assert!(c.peek(victim).is_none(), "追い出した {victim} が残っている");
        }
        c.insert(k, 1, k as u32);
        assert!(c.used_bytes() <= c.cap_bytes(), "k={k}: 容量超過");
        assert_eq!(c.len(), ((k as usize) + 1).min(100), "k={k}: 常駐数");
    }
    assert_eq!(c.stats().evictions, 400);
    // 抽選の母集団は実体の 2 倍 + 64 を超えない。
    let mut resident: Vec<u16> = (0..500u16).filter(|k| c.peek(k).is_some()).collect();
    resident.sort_unstable();
    resident.dedup();
    assert_eq!(resident.len(), 100, "常駐 ID が重複/欠落");
}

/// 抽選の母集団に消えた鍵が残っていても、必ず常駐している 1 本を追い出す。
///
/// 母集団 (ring) は insert でしか組み直さないので、大量に remove した直後は
/// 消えた鍵だらけになる。ここで抽選が全部外れると `victim` が `None` になり、
/// `make_room` が 1 本も追い出さずに Ok を返して容量を超える。
#[test]
fn lru_sampled_eviction_with_stale_ring_still_frees() {
    for live in 0..50u16 {
        let mut c: VramLru<u16, u32> = VramLru::with_policy_sample(1000, CachePolicy::Lru, 64);
        for k in 0..1000u16 {
            c.make_room_for(&k, 1).unwrap();
            c.insert(k, 1, k as u32);
        }
        for k in 0..1000u16 {
            if k != live {
                c.remove(&k);
            }
        }
        assert_eq!(c.len(), 1);
        // 予算を 0 に縮める → 常駐 1 本を必ず追い出す必要がある。
        c.set_cap(0);
        let ev = c.make_room(0).expect("0 バイトの余地は作れる");
        assert_eq!(
            c.used_bytes(),
            0,
            "live={live}: 抽選が外れて容量超過 (ev={ev:?})"
        );
        assert_eq!(c.len(), 0, "live={live}: 常駐が残った");
    }
}

/// 加算が usize を溢れる要求は TooBig。溢れを「小さい要求」と誤認しない。
#[test]
fn lru_overflowing_request_is_too_big() {
    let mut c: VramLru<u16, u32> = VramLru::new(100);
    c.reserve_pinned(60).unwrap();
    assert_eq!(c.pinned_bytes(), 60);
    // 60 + usize::MAX は溢れる → 必ず TooBig。
    assert!(
        c.make_room(usize::MAX).is_err(),
        "make_room が溢れを通過した"
    );
    assert!(
        c.make_room(usize::MAX - 59).is_err(),
        "境界の溢れを通過した"
    );
    // reserve_pinned も同じ。
    assert!(
        c.reserve_pinned(usize::MAX).is_err(),
        "reserve_pinned が溢れを通過した"
    );
    assert_eq!(c.pinned_bytes(), 60, "失敗した予約で pinned が増えた");
    assert_eq!(c.used_bytes(), 0);
}

/// 同じ key の再 insert はスロットを置き換え、二重所有にしない。
#[test]
fn lru_reinsert_same_key_replaces_slot() {
    let mut c: VramLru<u16, u32> = VramLru::new(100);
    c.make_room_for(&5, 10).unwrap();
    c.insert(5, 10, 1);
    assert_eq!(c.used_bytes(), 10);
    c.make_room_for(&5, 4).unwrap();
    c.insert(5, 4, 2);
    assert_eq!(c.len(), 1, "同じ key が二重に常駐");
    assert_eq!(c.used_bytes(), 4, "古いバイト数が残った");
    assert_eq!(c.peek(&5).copied(), Some(2));
}

// ---------------------------------------------------------------------------
// 4. 人気順プラン (pop_init)
// ---------------------------------------------------------------------------

/// プランは決定的で `(層, expert)` を重複させない。末尾が一番熱い。
#[test]
fn pop_plan_is_deterministic_and_unique() {
    let profiles = vec![
        Profile {
            n_layer: 3,
            n_expert: 4,
            ranks: vec![vec![1, 0], vec![2], vec![3, 2, 1]],
        },
        Profile::uniform(8, 16),
        Profile {
            n_layer: 2,
            n_expert: 3,
            ranks: vec![vec![0, 1, 2], vec![0, 1, 2]],
        },
        Profile::empty(4, 8),
    ];
    for p in profiles {
        let a = p.plan_ascending();
        let b = p.plan_ascending();
        assert_eq!(a, b, "同じ表でプランが違う");
        assert_plan_unique(&a, "plan");
        assert_eq!(a.len(), p.len());
        if let Some((l, e)) = p.ranks[0].first().map(|&e| (0u16, e)) {
            assert_eq!(a.last(), Some(&(l, e)), "末尾が rank 0 でない");
        }
        // 層ごとの本数は表の本数と一致する。
        for l in 0..p.ranks.len() {
            let n = a.iter().filter(|&&(ll, _)| ll as usize == l).count();
            assert_eq!(n, p.ranks[l].len(), "層 {l} の本数");
        }
    }
}

/// 予算の切り方: 0 / 1 本未満 / 全量超 のどれでも決定的で重複しない。
#[test]
fn pop_prefix_within_budget_edges() {
    let p = Profile {
        n_layer: 2,
        n_expert: 3,
        ranks: vec![vec![0, 1, 2], vec![0, 1, 2]],
    };
    let plan = p.plan_ascending();
    assert_eq!(plan.len(), 6);
    let expert_bytes = 100u64;

    // 予算 0 → 何も積まない。
    let zero = prefix_within_budget(&plan, 0, expert_bytes);
    assert!(zero.is_empty(), "予算 0 で {zero:?} を積んだ");

    // 1 本未満 (99 バイト) → 0 本。
    let less = prefix_within_budget(&plan, expert_bytes - 1, expert_bytes);
    assert!(less.is_empty(), "1 本未満で {less:?} を積んだ");

    // ちょうど 1 本 → 末尾 1 本 (一番熱い)。
    let one = prefix_within_budget(&plan, expert_bytes, expert_bytes);
    assert_eq!(one.len(), 1);
    assert_eq!(one[0], *plan.last().unwrap());

    // 全量を超える予算 → 全部。重複なし。
    let all = prefix_within_budget(&plan, expert_bytes * 100, expert_bytes);
    assert_eq!(all, plan);
    assert_plan_unique(&all, "all");

    // 途中の予算でも決定的で、末尾 (熱い側) から積む。
    for n in 0..=plan.len() as u64 {
        let a = prefix_within_budget(&plan, n * expert_bytes, expert_bytes);
        let b = prefix_within_budget(&plan, n * expert_bytes, expert_bytes);
        assert_eq!(a, b);
        assert_eq!(a.len(), n as usize);
        assert_plan_unique(&a, "partial");
        assert_eq!(a, plan[plan.len() - a.len()..].to_vec());
    }
}

/// 予算の純関数 (`fits` / `budget_full`) の端。
#[test]
fn budget_helpers_handle_edges() {
    // 0 予算: 0 バイトは載る、正のバイトは載らない。
    assert!(fits(0, 0, 0));
    assert!(!fits(0, 1, 0));
    assert!(!budget_full(0, 0, 0));
    assert!(budget_full(0, 1, 0));
    // ちょうど上限は載る、1 バイト超は載らない。
    assert!(fits(90, 10, 100));
    assert!(!fits(90, 11, 100));
    assert!(!budget_full(90, 10, 100));
    assert!(budget_full(90, 11, 100));
    // 足し算の溢れは「確実に超えている」= full。
    assert!(budget_full(usize::MAX, 1, usize::MAX));
    assert!(budget_full(usize::MAX - 1, 2, usize::MAX));
    assert!(!budget_full(usize::MAX - 1, 1, usize::MAX));
}

/// 使用回数からの表は回数の降順・同数は expert id 昇順で、重複しない。
#[test]
fn pop_from_counts_is_deterministic_and_unique() {
    let (nl, ne) = (2usize, 4usize);
    let mut cells = vec![0u32; nl * ne];
    // 層 0: expert 0/1/2 が同数 5、expert 3 は 0 回。
    cells[0] = 5;
    cells[1] = 5;
    cells[2] = 5;
    // 層 1: expert 3 が 9、expert 1 が 2。
    cells[ne + 3] = 9;
    cells[ne + 1] = 2;
    let c = Counts {
        dir: "m".to_string(),
        expert_bytes: 1,
        fingerprint: 0,
        n_layer: nl as u32,
        n_expert: ne as u32,
        cells,
    };
    let p = Profile::from_counts(&c, 4);
    assert_eq!(p.ranks[0], vec![0, 1, 2], "同数は id 昇順、0 回は除外");
    assert_eq!(p.ranks[1], vec![3, 1], "回数の降順");
    let q = Profile::from_counts(&c, 4);
    assert_eq!(p, q, "同じ回数で表が違う");
    // keep が expert 数を超えても重複しない。
    let p2 = Profile::from_counts(&c, 99);
    for row in &p2.ranks {
        let mut s = row.clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), row.len(), "重複: {row:?}");
    }
}
