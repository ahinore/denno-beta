//! Task P2832: `spec_ngram` (n-gram 投機的デコード辞書) の境界・短文脈・
//! 追い出し監査。
//!
//! 見るのは次の 3 群:
//!
//! 1. **境界入力**: 空履歴 / 次数より短い履歴 / `k = 0` / `n = 0` /
//!    `n > history.len()` / 同一トークン `[7; 4096]` / 全トークン一意の
//!    高カーディナリティ列。
//! 2. **不変条件**: 最長 suffix 優先、同じ入力で同じ draft (決定性)、
//!    32K 列でのメモリ上限と引き当ての履歴非依存 (CPU 上限)。
//! 3. **極端な設定**: `usize::MAX` / 0 の組み合わせで panic・slice 外参照が
//!    起きないこと。
//!
//! 期待値は実装の仕様 (最長 suffix → そのキーの**最後に現れた位置**の継続、
//! 末尾は `max_draft` で切れる) から手計算した固定値と、同じ仕様を素直に
//! 書いた参照実装 (`reference_draft`) の突き合わせで決める。CPU のみ・
//! 単スレッド・決定論的。GPU / CUDA / ファイル / 環境変数は触らない。

use std::time::{Duration, Instant};

use denno_engine::spec_ngram::{
    offer_draft, NgramIndex, DEFAULT_CAND_KEEP, DEFAULT_MAX_ENTRIES, DEFAULT_MAX_SUFFIX,
};

/// 32K トークン列 (長期ストリーム監査の長さ)。
const N32K: usize = 32_768;

/// 決定的な擬似乱数 (LCG)。環境やハッシュ順に依存しない。
fn lcg(seed: u64) -> impl FnMut() -> u32 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    }
}

/// `footprint_bytes` の上限 (設定値から計算)。`NgramIndex` の 1 エントリは
/// キー 1 本 + 候補 `cand_keep` 本まで、キーは挿入順キューにもう 1 部持つ。
fn footprint_bound(
    max_suffix: usize,
    max_entries: usize,
    cand_keep: usize,
    max_draft: usize,
) -> usize {
    // `Box<[u32]>` 1 本あたりのヒープヘッダ (実装側と同じ推定値)。
    const BOX: usize = 16;
    let key = max_suffix * 4 + BOX;
    let per_cand = BOX + max_draft * 4;
    max_entries * (key + cand_keep * per_cand + key)
}

/// 仕様を素直に書いた参照実装。
///
/// `fed` を辞書に登録済みの列、`query` を引き当ての末尾列として、
/// 長い suffix から順に「`fed` 内で最後に現れた位置 `i`」を探し、その位置の
/// 継続 `fed[i..i+max_draft]` を `k` 個まで返す。エントリ追い出し
/// (`max_entries`) が起きない大きさの設定でだけ使う。
fn reference_draft(
    fed: &[u32],
    query: &[u32],
    max_suffix: usize,
    max_draft: usize,
    k: usize,
) -> Vec<u32> {
    if k == 0 || max_draft == 0 || max_suffix == 0 {
        return Vec::new();
    }
    let n = max_suffix.min(query.len());
    for s in (1..=n).rev() {
        let key = &query[query.len() - s..];
        let mut latest = None;
        for i in (s..fed.len()).rev() {
            if &fed[i - s..i] == key {
                latest = Some(i);
                break;
            }
        }
        if let Some(i) = latest {
            let end = i.saturating_add(max_draft).min(fed.len());
            let cont = &fed[i..end];
            if !cont.is_empty() {
                return cont[..cont.len().min(k)].to_vec();
            }
        }
    }
    Vec::new()
}

/// `draft` の結果が `fed` の連続窓になっているか (継続は必ず列の一部)。
fn is_window_of(fed: &[u32], draft: &[u32]) -> bool {
    if draft.is_empty() {
        return true;
    }
    if draft.len() > fed.len() {
        return false;
    }
    (0..=fed.len() - draft.len()).any(|off| &fed[off..off + draft.len()] == draft)
}

// ------------------------------------------------------------ 空履歴 / k = 0

#[test]
fn empty_history_never_drafts_and_keeps_state_empty() {
    let mut d = NgramIndex::new(3, 100, 8, 4);
    for k in [0usize, 1, 4, usize::MAX] {
        assert!(d.draft(&[], k).is_empty(), "空履歴 draft k={k}");
        assert!(
            d.draft_after(&[], 0, k).is_empty(),
            "空履歴 draft_after k={k}"
        );
    }
    assert!(offer_draft(&d, &[], 7, 4, &[0.0f32; 8], 0.0).is_empty());
    assert!(offer_draft(&d, &[], 7, 4, &[0.0f32; 8], 1.0).is_empty());
    assert_eq!(d.len(), 0);
    assert_eq!(d.order_len(), 0);
    assert_eq!(d.fed(), 0);
    assert_eq!(d.footprint_bytes(), 0);

    // 空 feed は状態を 1 バイトも増やさない。
    d.feed(&[]);
    assert_eq!(d.fed(), 0, "空 feed は fed を進めない");
    assert!(d.is_empty());
    assert_eq!(d.footprint_bytes(), 0);
}

#[test]
fn k_zero_is_always_empty_and_does_not_mutate() {
    let mut d = NgramIndex::new(3, 100, 8, 4);
    d.feed(&[1, 2, 3, 4, 1, 2, 3]);
    let len = d.len();
    let fed = d.fed();
    let fp = d.footprint_bytes();
    assert!(d.draft(&[1, 2, 3], 0).is_empty(), "k=0 は常に空");
    assert!(d.draft_after(&[1, 2], 3, 0).is_empty());
    assert!(offer_draft(&d, &[1, 2], 3, 0, &[0.0f32; 8], 0.0).is_empty());
    // min_p が最大でも k=0 なら空 (フィルタ以前に候補が無い)。
    assert!(offer_draft(&d, &[1, 2], 3, 0, &[0.0f32; 8], 1.0).is_empty());
    assert_eq!(d.len(), len, "k=0 は辞書を変えない");
    assert_eq!(d.fed(), fed);
    assert_eq!(d.footprint_bytes(), fp);

    // `max_draft = 0` も同じく常に空 (キーは立つが継続が 0 長)。
    let mut z = NgramIndex::new(3, 100, 8, 0);
    z.feed(&[1, 2, 3]);
    assert!(z.draft(&[1, 2], 4).is_empty());
    assert!(z.draft_after(&[1], 2, 4).is_empty());
    assert!(offer_draft(&z, &[1], 2, 4, &[0.0f32; 8], 0.0).is_empty());
}

#[test]
fn max_suffix_zero_registers_nothing() {
    let mut d = NgramIndex::new(0, 100, 8, 4);
    d.feed(&[1, 2, 3, 4]);
    assert_eq!(d.len(), 0, "n=0 はキーを 1 本も作らない");
    assert_eq!(d.order_len(), 0);
    assert_eq!(d.footprint_bytes(), 0);
    assert_eq!(d.fed(), 4, "feed 自体は進む");
    for k in [1usize, 4, usize::MAX] {
        assert!(d.draft(&[1, 2, 3, 4], k).is_empty(), "n=0 draft k={k}");
        assert!(d.draft_after(&[1, 2, 3], 4, k).is_empty());
        assert!(offer_draft(&d, &[1, 2, 3], 4, k, &[0.0f32; 8], 0.0).is_empty());
    }
}

// ------------------------------------------------ 次数より短い履歴 / n > len

#[test]
fn history_shorter_than_n_uses_the_available_suffix() {
    // max_suffix = 5 に対し履歴は 3 トークン。最長 2-gram までしか引けない。
    let mut d = NgramIndex::new(5, 100, 8, 4);
    d.feed(&[10, 20, 30]);
    assert!(
        d.draft(&[10, 20, 30], 4).is_empty(),
        "次数ちょうどの末尾は未登録"
    );
    assert_eq!(d.draft(&[10, 20], 4), vec![30], "2-gram で引ける");
    assert_eq!(d.draft(&[20], 4), vec![30]);
    assert_eq!(d.draft(&[10], 4), vec![20, 30], "1-gram は継続が長い");

    // 伸ばすと 3-gram が立ち、短い suffix の継続も同じ位置のまま伸びる。
    d.feed(&[10, 20, 30, 40, 50]);
    assert_eq!(d.draft(&[10, 20, 30], 4), vec![40, 50]);
    assert_eq!(d.draft(&[10, 20, 30, 40], 4), vec![50]);
    assert!(
        d.draft(&[10, 20, 30, 40, 50], 4).is_empty(),
        "5-gram は未登録"
    );
    assert_eq!(
        d.draft(&[10], 4),
        vec![20, 30, 40, 50],
        "継続は max_draft=4 で頭打ち"
    );
}

#[test]
fn n_greater_than_history_is_clamped_not_panicking() {
    // 履歴長を大きく超える次数でも、長さは履歴で頭打ちになる。
    for &max_suffix in &[4usize, 64, 1_000, usize::MAX] {
        let mut d = NgramIndex::new(max_suffix, 1_000, 8, 4);
        d.feed(&[5, 6, 7]);
        assert_eq!(d.draft(&[5, 6], 4), vec![7], "max_suffix={max_suffix}");
        assert_eq!(d.draft(&[5], 4), vec![6, 7]);
        assert!(d.draft(&[5, 6, 7], 4).is_empty());
        // 空 / 1 トークンでも panic しない。
        assert!(d.draft(&[], 4).is_empty());
        assert_eq!(d.draft(&[5], 1), vec![6]);
        // `draft_after(&[], q0)` は `draft(&[q0])` と同じ (q0 だけの文脈)。
        assert_eq!(d.draft_after(&[], 5, 4), vec![6, 7], "max_suffix={max_suffix}");
        assert_eq!(d.draft_after(&[5], 6, 4), vec![7]);
        assert!(d.draft_after(&[], 99, 4).is_empty(), "未登録の q0");
    }
}

// ------------------------------------------------ 同一トークン / 高カーディナリティ

#[test]
fn repeated_identical_tokens_stay_bounded_and_stable() {
    let toks = vec![7u32; 4_096];
    let mut d = NgramIndex::new(
        DEFAULT_MAX_SUFFIX,
        DEFAULT_MAX_ENTRIES,
        DEFAULT_CAND_KEEP,
        4,
    );
    d.feed(&toks);
    // 立つキーは [7] / [7,7] / [7,7,7] の 3 本だけ。
    assert_eq!(d.len(), 3, "同一トークンのキーは 3 本");
    assert_eq!(d.order_len(), 3);
    assert_eq!(d.fed(), 4_096);
    let fp = d.footprint_bytes();
    assert!(
        fp <= footprint_bound(
            DEFAULT_MAX_SUFFIX,
            DEFAULT_MAX_ENTRIES,
            DEFAULT_CAND_KEEP,
            4
        ),
        "footprint={fp}"
    );
    let draft = d.draft(&toks, 4);
    assert!(!draft.is_empty(), "反復列では必ず引ける");
    assert!(draft.len() <= 4);
    assert!(draft.iter().all(|&t| t == 7), "draft={draft:?}");
    assert!(is_window_of(&toks, &draft));

    // 同じ列を何度 feed してもキー数も footprint も増えない (差分 feed)。
    for _ in 0..3 {
        d.feed(&toks);
        assert_eq!(d.len(), 3);
        assert!(d.footprint_bytes() <= fp, "再 feed で増えた");
        assert_eq!(d.draft(&toks, 4), draft);
    }

    // 1 トークンずつ伸ばす本番経路でも上限内で draft は k 以下。
    let mut inc = NgramIndex::new(3, 100, 8, 4);
    for j in 1..=4_096usize {
        inc.feed(&toks[..j]);
        let got = inc.draft(&toks[..j], 4);
        assert!(got.len() <= 4, "j={j} draft={got:?}");
    }
    assert_eq!(inc.len(), 3);
    assert!(inc.footprint_bytes() <= fp);
}

#[test]
fn high_cardinality_stream_is_bounded_and_exact() {
    // 全トークン一意。キーは約 3 x 32K 本立ち、既定上限 10 万に収まる。
    let toks: Vec<u32> = (0..N32K as u32).map(|i| 1_000_000 + i).collect();
    let mut d = NgramIndex::new(3, DEFAULT_MAX_ENTRIES, 8, 4);
    d.feed(&toks);
    assert!(d.len() <= DEFAULT_MAX_ENTRIES, "len={}", d.len());
    assert_eq!(d.order_len(), d.len(), "FIFO キューと map が食い違う");
    assert!(
        d.footprint_bytes() <= footprint_bound(3, DEFAULT_MAX_ENTRIES, 8, 4),
        "footprint={}",
        d.footprint_bytes()
    );
    // 一意列なので末尾のどの suffix にも継続が無い。
    assert!(d.draft(&toks, 4).is_empty(), "一意列の末尾に継続は無い");
    // 中間の窓はその直後 4 トークンを引ける。
    let p = 1_000usize;
    let want: Vec<u32> = (0..4).map(|j| 1_000_000 + (p + j) as u32).collect();
    assert_eq!(d.draft(&toks[..p], 4), want);
    assert_eq!(d.draft_after(&toks[..p - 1], toks[p - 1], 4), want);

    // 上限を小さくすると FIFO で古いキーが落ちる (メモリは上限で頭打ち)。
    let mut small = NgramIndex::new(3, 1_024, 8, 4);
    small.feed(&toks);
    assert_eq!(small.len(), 1_024, "上限ちょうどまで保持");
    assert_eq!(small.order_len(), 1_024);
    assert!(
        small.footprint_bytes() <= footprint_bound(3, 1_024, 8, 4),
        "footprint={}",
        small.footprint_bytes()
    );
    assert!(
        small.draft(&toks[..10], 4).is_empty(),
        "最古のキーが残っている"
    );
}

// ---------------------------------------------------------- 最長 suffix 優先

#[test]
fn longest_suffix_match_has_priority_over_shorter() {
    // [1,2,3] は 2 回現れ、継続が違う。最長の 3-gram は後者の [9]。
    // 2-gram [1,2] の継続は [3,9]。短い方から引くと [3,9] になってしまう。
    let toks = [1u32, 2, 3, 4, 1, 2, 3, 9];
    let mut d = NgramIndex::new(3, 100, 8, 4);
    d.feed(&toks);

    assert_eq!(d.draft(&[1, 2, 3], 4), vec![9], "最長 3-gram が優先");
    assert_eq!(d.draft(&[1, 2], 4), vec![3, 9], "2-gram の継続");
    assert_eq!(d.draft(&[1, 2, 3], 1), vec![9]);
    // q0 込みの経路も同じ (confirmed ++ [q0] の末尾 3 個で引く)。
    assert_eq!(d.draft_after(&[1, 2], 3, 4), vec![9]);
    assert_eq!(
        offer_draft(&d, &[1, 2], 3, 4, &[0.0f32; 16], 0.0),
        vec![9]
    );
    // 最長のキーが無い末尾では 1 段短い suffix に落ちる。
    assert_eq!(d.draft(&[2, 3], 4), vec![9], "3-gram 無し→2-gram");
    // [3] も 2 回現れるので、こちらは最後の出現 (継続 [9]) が勝つ。
    assert_eq!(d.draft(&[3], 4), vec![9], "1-gram も最後の出現");

    // 段を落とす例: 3-gram [9,6,7] は未登録、2-gram [6,7] が [8] を引く。
    let mut f = NgramIndex::new(3, 100, 8, 4);
    f.feed(&[5, 6, 7, 8]);
    assert_eq!(f.draft(&[9, 6, 7], 4), vec![8], "3-gram 無し→2-gram へ降格");
    assert_eq!(f.draft(&[9, 7], 4), vec![8], "2-gram 無し→1-gram へ降格");
    assert!(f.draft(&[9, 99], 4).is_empty(), "どの次数でも未登録");
}

// ------------------------------------------------------------ 決定性 / 参照一致

#[test]
fn draft_is_deterministic_across_instances_and_repeats() {
    let mut rng = lcg(0x2832_2832_2832_2832);
    let toks: Vec<u32> = (0..512).map(|_| rng() % 64).collect();

    let build = || {
        let mut d = NgramIndex::new(3, 100, 8, 4);
        d.feed(&toks);
        d
    };
    let a = build();
    let b = build();
    for p in (0..=toks.len()).step_by(7) {
        for k in [1usize, 2, 4, 9] {
            let x = a.draft(&toks[..p], k);
            assert_eq!(x, b.draft(&toks[..p], k), "p={p} k={k}");
            assert_eq!(x, a.draft(&toks[..p], k), "同じ辞書で 2 回目が違う");
        }
        let q0 = toks[p % toks.len()];
        assert_eq!(
            a.draft_after(&toks[..p], q0, 4),
            b.draft_after(&toks[..p], q0, 4),
            "p={p}"
        );
    }
}

#[test]
fn draft_matches_reference_model_on_random_small_streams() {
    // エントリ追い出しが起きない設定で、実装と参照実装を全 suffix / 全 k で比較。
    let mut rng = lcg(0xdead_2832_beef_2832);
    for trial in 0..120usize {
        let max_suffix = [1usize, 2, 3, 5][trial % 4];
        let max_draft = [1usize, 2, 4, 8][(trial / 4) % 4];
        let len = trial % 41;
        let vocab = [2u32, 3, 5, 17][(trial / 16) % 4];
        let toks: Vec<u32> = (0..len).map(|_| rng() % vocab).collect();
        let mut d = NgramIndex::new(max_suffix, 100_000, 64, max_draft);
        d.feed(&toks);

        for p in 0..=toks.len() {
            for k in [1usize, 2, 4, 9] {
                let got = d.draft(&toks[..p], k);
                let want = reference_draft(&toks, &toks[..p], max_suffix, max_draft, k);
                assert_eq!(
                    got, want,
                    "trial={trial} suffix={max_suffix} draft={max_draft} p={p} k={k} toks={toks:?}"
                );
                // 返り値は常に列の連続窓で、k と max_draft を超えない。
                assert!(got.len() <= k.min(max_draft), "長さ超過: {got:?}");
                assert!(is_window_of(&toks, &got), "窓でない: {got:?}");
            }
            if p > 0 {
                let q0 = toks[p - 1];
                let got = d.draft_after(&toks[..p - 1], q0, 4);
                let mut q = toks[..p - 1].to_vec();
                q.push(q0);
                let want = reference_draft(&toks, &q, max_suffix, max_draft, 4);
                assert_eq!(got, want, "trial={trial} draft_after p={p}");
            }
        }
    }
}

// ------------------------------------------------------ 追い出し / 縮小 feed

#[test]
fn fifo_eviction_keeps_latest_keys_and_bounds() {
    // 一意列 + 上限 4 で、最後に挿入された 4 キーだけが残る。
    let toks: Vec<u32> = (0..64u32).map(|i| 1_000 + i).collect();
    let mut d = NgramIndex::new(2, 4, 2, 2);
    d.feed(&toks);
    assert_eq!(d.len(), 4);
    assert_eq!(d.order_len(), 4);
    assert!(d.footprint_bytes() <= footprint_bound(2, 4, 2, 2));
    assert!(d.draft(&[1_000], 2).is_empty(), "最古のキーが残っている");
    assert_eq!(d.draft(&[1_061], 2), vec![1_062, 1_063], "直近の 1-gram");
    assert_eq!(d.draft(&[1_062], 2), vec![1_063]);
    assert_eq!(
        d.draft(&[1_060, 1_061], 2),
        vec![1_062, 1_063],
        "直近の 2-gram"
    );

    // 縮小 feed で基準点が 0 に戻っても、既存エントリは壊れない。
    d.feed(&[5, 6]);
    assert_eq!(d.fed(), 64, "fed は後退しない");
    assert!(d.len() <= 4);
    assert_eq!(d.order_len(), d.len());

    // さらに伸ばすと差分だけ登録され、上限内で引ける。
    d.feed(&[1_000, 1_001, 1_002, 1_003]);
    assert_eq!(d.fed(), 64);
    assert!(d.len() <= 4);
    assert_eq!(d.order_len(), d.len());
    assert!(d.footprint_bytes() <= footprint_bound(2, 4, 2, 2));
}

// ------------------------------------------------ 32K の CPU 上限 (履歴非依存)

#[test]
fn lookup_on_32k_history_is_history_independent_and_fast() {
    const PERIOD: usize = 37;
    let val = |i: usize| (i % PERIOD) as u32 + 100;
    let toks: Vec<u32> = (0..N32K).map(val).collect();
    let mut d = NgramIndex::new(
        DEFAULT_MAX_SUFFIX,
        DEFAULT_MAX_ENTRIES,
        DEFAULT_CAND_KEEP,
        4,
    );
    let t0 = Instant::now();
    d.feed(&toks);
    let feed_elapsed = t0.elapsed();
    assert!(
        feed_elapsed < Duration::from_secs(10),
        "32K feed が {feed_elapsed:?} (O(n^2) の疑い)"
    );
    assert!(d.len() <= DEFAULT_MAX_ENTRIES);
    assert!(
        d.footprint_bytes()
            <= footprint_bound(
                DEFAULT_MAX_SUFFIX,
                DEFAULT_MAX_ENTRIES,
                DEFAULT_CAND_KEEP,
                4
            ),
        "footprint={}",
        d.footprint_bytes()
    );

    // 末尾 8 トークンだけ渡しても全履歴を渡しても同じ (履歴を走査しない)。
    for p in (N32K - 2_000..=N32K).step_by(37) {
        let full = d.draft(&toks[..p], 4);
        let tail = d.draft(&toks[p - 8..p], 4);
        assert_eq!(full, tail, "p={p}");
        let q0 = toks[p - 1];
        let full_after = d.draft_after(&toks[..p - 1], q0, 4);
        let tail_after = d.draft_after(&toks[p - 8..p - 1], q0, 4);
        assert_eq!(full_after, tail_after, "p={p}");
    }

    // 全履歴を渡す引き当てを大量に呼んでも履歴長に比例しない (CPU 上限)。
    let t1 = Instant::now();
    let mut acc = 0usize;
    for i in 0..100_000usize {
        acc += d.draft_after(&toks, (i % PERIOD) as u32 + 100, 4).len();
    }
    let lookup_elapsed = t1.elapsed();
    assert!(acc > 0, "1 件も引けていない");
    assert!(
        lookup_elapsed < Duration::from_secs(10),
        "32K 履歴で 10 万回の引き当てが {lookup_elapsed:?} (履歴走査の疑い)"
    );
}

#[test]
fn random_operation_sequences_keep_invariants() {
    // 本番の単調増加 feed だけでなく、縮小 feed / 別列の feed (呼び出し側の
    // 誤用) を混ぜても、上限・キュー整合・draft の長さ・draft_after の同値性が
    // 崩れないこと。panic の探索も兼ねる。
    let mut rng = lcg(0x5eed_2832_5eed_2832);
    for trial in 0..200usize {
        let max_suffix = [0usize, 1, 2, 3, 7][trial % 5];
        let max_entries = [0usize, 1, 2, 7, 64, 1_000][(trial / 5) % 6];
        let cand_keep = [0usize, 1, 2, 3, 8][(trial / 30) % 5];
        let max_draft = [0usize, 1, 2, 4, 16][(trial / 150) % 5];
        let mut d = NgramIndex::new(max_suffix, max_entries, cand_keep, max_draft);
        let mut hist: Vec<u32> = Vec::new();
        for step in 0..60usize {
            match rng() % 5 {
                0 | 1 => {
                    let add = 1 + (rng() % 3) as usize;
                    for _ in 0..add {
                        hist.push(rng() % 9);
                    }
                    d.feed(&hist);
                }
                2 => {
                    // 縮小 feed (誤用)。基準点が 0 に戻る経路。
                    if !hist.is_empty() {
                        let keep = (rng() as usize) % (hist.len() + 1);
                        hist.truncate(keep);
                        d.feed(&hist);
                    }
                }
                3 => {
                    // 直前の履歴と無関係な短い列。
                    let n = (rng() % 6) as usize;
                    let alt: Vec<u32> = (0..n).map(|_| rng() % 9).collect();
                    d.feed(&alt);
                }
                _ => {}
            }
            assert_eq!(d.order_len(), d.len(), "trial={trial} step={step} キュー不一致");
            assert!(d.len() <= max_entries, "trial={trial} step={step}");
            let k = [0usize, 1, 4, usize::MAX][(rng() % 4) as usize];
            let draft = d.draft(&hist, k);
            assert!(
                draft.len() <= k.min(max_draft),
                "trial={trial} step={step} k={k} draft={draft:?}"
            );
            let q0 = rng() % 9;
            let after = d.draft_after(&hist, q0, k);
            assert!(after.len() <= k.min(max_draft));
            // draft_after は confirmed ++ [q0] を draft に渡すのと同じ。
            let mut q = hist.clone();
            q.push(q0);
            assert_eq!(
                after,
                d.draft(&q, k),
                "trial={trial} step={step} k={k} q0={q0}"
            );
        }
    }
}

// -------------------------------------------------- 極端な設定 (panic しない)

#[test]
fn extreme_configs_never_panic_or_go_out_of_bounds() {
    let inputs: [&[u32]; 4] = [
        &[],
        &[5],
        &[7u32; 64],
        &[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7,
            8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        ],
    ];
    let configs: [(usize, usize, usize, usize); 9] = [
        (usize::MAX, 1_000, 8, 4),
        (3, usize::MAX, 8, 4),
        (3, 1_000, usize::MAX, 4),
        (3, 1_000, 8, usize::MAX),
        (usize::MAX, usize::MAX, usize::MAX, usize::MAX),
        (0, 0, 0, 0),
        (1, 1, 1, 1),
        (2, 0, 8, 4),
        (3, 0, 0, 0),
    ];
    let logits: [&[f32]; 4] = [
        &[],
        &[0.0; 8],
        &[f32::NAN; 8],
        &[f32::INFINITY, f32::NEG_INFINITY, 0.0],
    ];
    let min_ps = [0.0f32, 1.0, f32::NAN, f32::INFINITY];

    for &(max_suffix, max_entries, cand_keep, max_draft) in &configs {
        for input in inputs {
            let mut d = NgramIndex::new(max_suffix, max_entries, cand_keep, max_draft);
            d.feed(input);
            assert_eq!(d.order_len(), d.len(), "設定 {configs:?} でキュー不一致");
            for k in [0usize, 1, 4, usize::MAX] {
                let draft = d.draft(input, k);
                assert!(draft.len() <= input.len(), "draft が履歴より長い");
                assert!(
                    draft.len() <= k.min(max_draft),
                    "draft が k / max_draft を超えた: {draft:?}"
                );
                assert!(is_window_of(input, &draft), "窓でない draft: {draft:?}");
                let after = d.draft_after(input, 0, k);
                assert!(after.len() <= k.min(max_draft));
                assert!(is_window_of(input, &after));
                for lg in logits {
                    for &mp in &min_ps {
                        let out = offer_draft(&d, input, 0, k, lg, mp);
                        assert!(out.len() <= k.min(max_draft));
                        assert!(is_window_of(input, &out));
                    }
                }
            }
        }
    }
}
