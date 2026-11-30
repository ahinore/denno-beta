//! Task 3267: 投機的デコードの下支え構造 (`spec_ngram::NgramIndex` /
//! `offer_draft`) の監査。
//!
//! 見るのは次の 3 点。
//!
//! 1. **メモリ上限 (strict ceiling)**: エントリ数が `max_entries` を超えない、
//!    挿入順 FIFO キュー (`order_len`) と map (`len`) が食い違わない、
//!    `footprint_bytes` (キー + 継続候補 + 挿入順キュー) が設定値から計算した
//!    上限を超えない。上限に達したら**ちょうど** `max_entries` で頭打ちになる。
//! 2. **同数 (tie) 下の駆逐の決定性**: 出現回数が全部 1 の同点キーを溢れさせた
//!    とき、残るのは「最後に挿入した `max_entries` 本」で、2 つの独立した
//!    index (HashMap のハッシュ種が別) でも `len` / `order_len` /
//!    `footprint_bytes` / draft が一致する。ハッシュ順に依存しない。
//! 3. **空 / 1 トークン列で panic しない**: `feed` / `draft` / `draft_after` /
//!    `offer_draft` を空列・1 トークン・`k=0`・`usize::MAX` 近傍で呼んでも
//!    panic・slice 外参照・capacity overflow が起きない。
//!
//! 期待値は周期 / 挿入順から手計算した固定値。CPU のみ・単スレッド・
//! 決定論的。GPU / CUDA / ファイル / 環境変数は触らない。
//! src は未変更 (監査で実バグは見つからなかった)。

use denno_engine::spec_ngram::{
    offer_draft, NgramIndex, DEFAULT_CAND_KEEP, DEFAULT_MAX_ENTRIES, DEFAULT_MAX_SUFFIX,
};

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

/// `footprint_bytes` の上限 (設定値から計算)。1 エントリはキー 1 本 +
/// 候補 `cand_keep` 本まで、キーは挿入順キューにもう 1 部。
/// 実装側と同じ `Box<[u32]>` ヒープヘッダ推定値 (16 B) を使う。
fn footprint_bound(
    max_suffix: usize,
    max_entries: usize,
    cand_keep: usize,
    max_draft: usize,
) -> usize {
    const BOX: usize = 16;
    let key = max_suffix * 4 + BOX;
    let per_cand = BOX + max_draft * 4;
    // saturating で極端な設定でも溢れないようにする (上限計算専用)。
    max_entries.saturating_mul(
        key.saturating_add(cand_keep.saturating_mul(per_cand))
            .saturating_add(key),
    )
}

// ---------------------------------------------------- 1. メモリ上限 (strict)

#[test]
fn memory_ceiling_holds_across_streams_and_configs() {
    // 小さい上限 (8/16/64) と本番既定 (100_000) を混ぜる。
    let configs = [
        (1usize, 8usize, 1usize, 1usize),
        (2, 16, 2, 2),
        (3, 64, 4, 4),
        (
            DEFAULT_MAX_SUFFIX,
            DEFAULT_MAX_ENTRIES,
            DEFAULT_CAND_KEEP,
            4,
        ),
    ];
    const N: usize = 4_096;

    // 4 種のストリーム (乱数 / 高カーディナリティ / 反復 / 単一トークン)。
    let mut rng = lcg(0x9e37_79b9_7f4a_7c15);
    let random: Vec<u32> = (0..N).map(|_| rng() % 512).collect();
    let unique: Vec<u32> = (0..N as u32).collect();
    let cyclic: Vec<u32> = (0..N).map(|i| (i % 5) as u32).collect();
    let single: Vec<u32> = vec![7; N];
    let streams = [&random, &unique, &cyclic, &single];

    for &(suf, ent, cand, draft) in &configs {
        let bound = footprint_bound(suf, ent, cand, draft);
        for (si, toks) in streams.iter().enumerate() {
            let mut d = NgramIndex::new(suf, ent, cand, draft);
            d.feed(toks);
            assert!(
                d.len() <= ent,
                "cfg=({suf},{ent},{cand},{draft}) stream={si}: len={} > 上限",
                d.len()
            );
            assert_eq!(
                d.order_len(),
                d.len(),
                "cfg=({suf},{ent},{cand},{draft}) stream={si}: FIFO キューと map が食い違う"
            );
            assert!(
                d.footprint_bytes() <= bound,
                "cfg=({suf},{ent},{cand},{draft}) stream={si}: footprint={} > bound={bound}",
                d.footprint_bytes()
            );

            // 再 feed (差分経路) で上限・キュー整合が崩れない。
            d.feed(toks);
            assert!(
                d.len() <= ent,
                "cfg=({suf},{ent},{cand},{draft}) stream={si}: 再 feed 後 len"
            );
            assert_eq!(d.order_len(), d.len());
            assert!(
                d.footprint_bytes() <= bound,
                "cfg=({suf},{ent},{cand},{draft}) stream={si}: 再 feed 後 footprint"
            );
        }
    }
}

#[test]
fn ceiling_saturates_exactly_at_max_entries_and_evicts_oldest() {
    // 一意な単調列 (各キーの出現回数は 1 で同点)。max_suffix=1, max_draft=1。
    // i=1..999 がキー [0]..[998] を 1 本ずつ立てる (継続は次のトークン)。
    let toks: Vec<u32> = (0..1_000).collect();
    let mut d = NgramIndex::new(1, 32, 2, 1);
    d.feed(&toks);

    assert_eq!(d.len(), 32, "上限ちょうどで頭打ちになる");
    assert_eq!(d.order_len(), 32);
    assert!(
        d.footprint_bytes() <= footprint_bound(1, 32, 2, 1),
        "footprint={}",
        d.footprint_bytes()
    );

    // 残るのは最後に挿入した 32 キー [967]..[998]。古いキーは落ちる。
    assert!(d.draft(&[0], 1).is_empty(), "最古の [0] が残っている");
    assert!(d.draft(&[966], 1).is_empty(), "[966] が残っている");
    assert_eq!(d.draft(&[967], 1), vec![968], "境界の最古が残る");
    assert_eq!(d.draft(&[998], 1), vec![999], "最新キーが残る");
}

#[test]
fn footprint_is_bounded_when_stream_grows_incrementally() {
    // 1 トークンずつ伸ばす本番相当の feed。footprint は常に上限以下で、
    // 到達後は上限で頭打ち (単調増加し続けない)。
    const ENT: usize = 128;
    let bound = footprint_bound(3, ENT, 8, 4);
    let mut rng = lcg(0x1234_5678_9abc_def0);
    let toks: Vec<u32> = (0..3_000).map(|_| rng() % 2_000).collect();
    let mut d = NgramIndex::new(3, ENT, 8, 4);
    let mut max_seen = 0usize;
    for j in 1..=toks.len() {
        d.feed(&toks[..j]);
        let fp = d.footprint_bytes();
        assert!(fp <= bound, "j={j}: footprint={fp} > bound={bound}");
        assert!(d.len() <= ENT);
        assert_eq!(d.order_len(), d.len());
        max_seen = max_seen.max(fp);
    }
    // エントリ上限には到達し、footprint は最後まで上限以下に収まる
    // (伸ばし続けても上限を超えない = 頭打ち)。
    assert_eq!(d.len(), ENT, "エントリ上限に到達していない");
    assert!(max_seen <= bound, "max_seen={max_seen} > bound={bound}");
    assert!(
        d.footprint_bytes() <= bound,
        "最終 footprint={} > bound={bound}",
        d.footprint_bytes()
    );
}

// --------------------------------------- 2. 同数 (tie) 下の駆逐の決定性

#[test]
fn tie_count_eviction_keeps_last_max_entries_deterministically() {
    // 出現回数が全部 1 の同点キー。max_suffix=1, max_draft=1, cand_keep=2。
    // i=1..7 がキー [100]..[106] を立て、継続は次のトークン。
    let toks: Vec<u32> = (100..108).collect();
    let mut d = NgramIndex::new(1, 4, 2, 1);
    d.feed(&toks);

    assert_eq!(d.len(), 4, "上限 4 で頭打ち");
    assert_eq!(d.order_len(), 4);
    // 同点 (回数 1) でも FIFO は「最古から落とす」を決定的に選ぶ。
    assert!(d.draft(&[100], 1).is_empty(), "[100] は落ちる");
    assert!(d.draft(&[101], 1).is_empty(), "[101] は落ちる");
    assert!(d.draft(&[102], 1).is_empty(), "[102] は落ちる");
    assert_eq!(d.draft(&[103], 1), vec![104]);
    assert_eq!(d.draft(&[104], 1), vec![105]);
    assert_eq!(d.draft(&[105], 1), vec![106]);
    assert_eq!(d.draft(&[106], 1), vec![107]);

    // 上限を全キー数 (7) より大きくすれば同点でも 1 本も落ちない。
    let mut wide = NgramIndex::new(1, 8, 2, 1);
    wide.feed(&toks);
    assert_eq!(wide.len(), 7, "上限が足りていれば全キーが残る");
    assert_eq!(wide.draft(&[100], 1), vec![101]);
    assert_eq!(wide.draft(&[106], 1), vec![107]);
}

#[test]
fn eviction_result_is_hash_seed_independent() {
    // Rust の HashMap はインスタンスごとに別のハッシュ種を持つ。同じ入力で
    // 作った独立な index 同士で、駆逐の結果 (生存集合) が完全一致することは
    // 「駆逐が map の反復順に依存しない」ことの直接の証拠になる。
    let mut rng = lcg(0x0bad_c0de_dead_beef);
    let toks: Vec<u32> = (0..5_000).map(|_| rng() % 1_500).collect();
    let configs = [
        (1usize, 32usize, 1usize, 1usize),
        (3, 200, 4, 4),
        (2, 1_000, 8, 3),
    ];
    let queries: Vec<Vec<u32>> = (0..64u32).map(|i| vec![i % 8]).collect();

    for &(suf, ent, cand, draft) in &configs {
        let build = || {
            let mut d = NgramIndex::new(suf, ent, cand, draft);
            d.feed(&toks);
            d
        };
        let a = build();
        let b = build();
        let c = build();

        for d in [&a, &b, &c] {
            assert!(d.len() <= ent);
            assert_eq!(d.order_len(), d.len());
        }
        assert_eq!(
            a.len(),
            b.len(),
            "cfg=({suf},{ent},{cand},{draft}): len 不一致"
        );
        assert_eq!(a.len(), c.len());
        assert_eq!(a.footprint_bytes(), b.footprint_bytes(), "footprint 不一致");
        assert_eq!(a.footprint_bytes(), c.footprint_bytes());

        // 生存集合 (draft の引き当て) も 3 者で一致する。
        for q in &queries {
            let da = a.draft(q, draft);
            let db = b.draft(q, draft);
            let dc = c.draft(q, draft);
            assert_eq!(
                da, db,
                "cfg=({suf},{ent},{cand},{draft}) q={q:?}: draft 不一致"
            );
            assert_eq!(
                da, dc,
                "cfg=({suf},{ent},{cand},{draft}) q={q:?}: draft 不一致"
            );
        }
    }
}

#[test]
fn per_key_candidate_ties_stay_bounded_and_latest_wins() {
    // 同じキー [5] に多数の継続候補 (重複 = 同点) を積む。cand_keep=3 で
    // 候補数は頭打ち、footprint は上限内、draft は最新候補を返す。
    let mut d = NgramIndex::new(1, 64, 3, 2);
    let mut stream = Vec::new();
    for c in [10u32, 11, 10, 12, 13, 10, 14] {
        stream.push(5);
        stream.push(c);
    }
    d.feed(&stream);
    assert!(
        d.footprint_bytes() <= footprint_bound(1, 64, 3, 2),
        "footprint={}",
        d.footprint_bytes()
    );
    // 最新の継続は [14] (末尾の 5 の次)。max_draft=2 だが継続は 1 トークン。
    assert_eq!(d.draft(&[5], 2), vec![14]);

    // 同じ入力を別 index に流しても同じ (決定性)。
    let mut e = NgramIndex::new(1, 64, 3, 2);
    e.feed(&stream);
    assert_eq!(e.footprint_bytes(), d.footprint_bytes());
    assert_eq!(e.draft(&[5], 2), d.draft(&[5], 2));
}

// ------------------------------- 3. 空 / 1 トークン列で panic しない

#[test]
fn empty_prompt_never_panics() {
    let mut d = NgramIndex::new(3, 100, 8, 4);
    assert!(d.is_empty());
    assert_eq!(
        (d.len(), d.order_len(), d.fed(), d.footprint_bytes()),
        (0, 0, 0, 0)
    );

    // 空 feed は fed を進めない。
    d.feed(&[]);
    assert_eq!((d.len(), d.fed()), (0, 0));

    // 空列での引き当てはすべて空 (k の値によらない)。
    for k in [0usize, 1, 4, usize::MAX] {
        assert!(d.draft(&[], k).is_empty(), "draft 空列 k={k}");
        assert!(
            d.draft_after(&[], 0, k).is_empty(),
            "draft_after 空列 k={k}"
        );
        assert!(d.draft_after(&[], u32::MAX, k).is_empty());
        assert!(offer_draft(&d, &[], 0, k, &[], 0.0).is_empty());
    }
    // 空 logits / NaN / 語彙外でも panic しない。
    assert!(offer_draft(&d, &[], 0, 4, &[0.0f32, 1.0], 1.0).is_empty());
    assert!(offer_draft(&d, &[], 0, 4, &[f32::NAN; 3], 0.5).is_empty());
    assert!(d.is_empty(), "引き当ては辞書を変えない");
}

#[test]
fn single_token_prompt_never_panics_and_registers_continuation() {
    let mut d = NgramIndex::new(3, 100, 8, 4);
    d.feed(&[7]);
    assert_eq!(d.fed(), 1);
    // 1 トークンだけでは suffix が無いのでキーは立たない (panic もしない)。
    assert_eq!(d.len(), 0);
    assert!(d.draft(&[7], 4).is_empty());
    assert!(d.draft(&[7], 0).is_empty());
    assert!(d.draft(&[7], usize::MAX).is_empty());
    assert!(d.draft_after(&[], 7, 4).is_empty());
    assert!(offer_draft(&d, &[], 7, 4, &[], 0.0).is_empty());

    // 2 トークン目で継続が 1 本立つ。
    d.feed(&[7, 8]);
    assert_eq!(d.draft(&[7], 4), vec![8]);
    assert_eq!(d.draft(&[7], 0), Vec::<u32>::new(), "k=0 は空");
    assert_eq!(d.draft(&[7], usize::MAX), vec![8], "k=MAX でも 1 本");
    assert_eq!(d.draft_after(&[], 7, 4), vec![8], "q0 のみの経路");
    assert_eq!(offer_draft(&d, &[], 7, 4, &[], 0.0), vec![8]);

    // 3 トークン目で継続が伸びる (短い候補は残らない)。
    d.feed(&[7, 8, 9]);
    assert_eq!(d.draft(&[7], 4), vec![8, 9]);
    assert_eq!(d.draft_after(&[], 7, 4), vec![8, 9]);
}

#[test]
fn extreme_configs_on_tiny_input_never_panic() {
    // 退化 (0) と極端 (usize::MAX) の全組み合わせで、空 / 1 トークン / 2 トークン
    // 入力を通す。panic・capacity overflow・slice 外参照が起きないこと。
    let vals = [0usize, 1, usize::MAX];
    for &suf in &vals {
        for &ent in &vals {
            for &cand in &vals {
                for &draft in &vals {
                    let mut d = NgramIndex::new(suf, ent, cand, draft);
                    d.feed(&[]);
                    d.feed(&[7]);
                    d.feed(&[7, 8]);
                    d.feed(&[7, 8, 9, 7, 8]);
                    let _ = d.draft(&[7], 4);
                    let _ = d.draft(&[7, 8], usize::MAX);
                    let _ = d.draft_after(&[], 7, 4);
                    let _ = d.draft_after(&[7, 8], 9, usize::MAX);
                    let _ = offer_draft(&d, &[7], 8, 4, &[], 0.0);
                    // 上限は常に守られる (ent = usize::MAX なら自明)。
                    assert!(
                        d.len() <= ent,
                        "suf={suf} ent={ent} cand={cand} draft={draft}"
                    );
                    assert_eq!(d.order_len(), d.len());
                }
            }
        }
    }
}

#[test]
fn zero_capacity_variants_hold_nothing_and_do_not_leak() {
    let toks: Vec<u32> = (0..500).map(|i| (i % 17) as u32).collect();

    // max_entries = 0: 何も保持しない。
    let mut zero_ent = NgramIndex::new(3, 0, 8, 4);
    zero_ent.feed(&toks);
    assert_eq!(
        (
            zero_ent.len(),
            zero_ent.order_len(),
            zero_ent.footprint_bytes()
        ),
        (0, 0, 0)
    );
    assert!(zero_ent.draft(&toks, 4).is_empty());

    // max_suffix = 0: キーが立たない。
    let mut zero_suf = NgramIndex::new(0, 4_096, 8, 4);
    zero_suf.feed(&toks);
    assert_eq!((zero_suf.len(), zero_suf.footprint_bytes()), (0, 0));
    assert!(zero_suf.draft(&toks, 4).is_empty());
    assert!(zero_suf.draft_after(&toks, 0, 4).is_empty());

    // cand_keep = 0: 継続を 1 本も持たない (キーも立たない)。
    let mut zero_cand = NgramIndex::new(3, 4_096, 0, 4);
    zero_cand.feed(&toks);
    assert_eq!((zero_cand.len(), zero_cand.footprint_bytes()), (0, 0));
    assert!(zero_cand.draft(&toks, 4).is_empty());

    // max_draft = 0: キーは立つが継続が常に空なので引けない。上限は守る。
    let mut zero_draft = NgramIndex::new(3, 4_096, 8, 0);
    zero_draft.feed(&toks);
    assert!(zero_draft.len() <= 4_096);
    assert_eq!(zero_draft.order_len(), zero_draft.len());
    assert!(
        zero_draft.footprint_bytes() <= footprint_bound(3, 4_096, 8, 0),
        "footprint={}",
        zero_draft.footprint_bytes()
    );
    assert!(zero_draft.draft(&toks, 4).is_empty());
}
