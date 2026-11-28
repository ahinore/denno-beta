//! Task P2462: `spec_ngram` (n-gram 投機的デコード辞書) の 32K トークン長期
//! ストリーム監査。反復コード / 乱数 / 周期パターンの 3 種を流して、
//!
//! - **O(1) の引き当て**: `draft` / `draft_after` の結果が履歴長に依存しない
//!   (渡す列の末尾 `max_suffix` 個だけで決まる) こと。
//! - **メモリ上限**: エントリ数が `max_entries` を超えず、`footprint_bytes`
//!   (キー + 継続候補 + 挿入順キューの推定バイト) が設定値から計算した上限を
//!   超えないこと。FIFO キュー (`order_len`) と `len` が食い違わないこと。
//! - **パニックしない**: 縮小 feed / 追い出し / 退化した設定
//!   (`max_suffix=0` / `max_entries=0` / `cand_keep=0` / `max_draft=0`) /
//!   極端な設定 (`usize::MAX` 近傍) でも panic・abort しないこと。
//!
//! 期待値は周期から手計算した固定値。CPU のみ・単スレッド・決定論的。
//! GPU / CUDA / ファイル / 環境変数は触らない。

use std::time::{Duration, Instant};

use denno_engine::spec_ngram::{
    offer_draft, NgramIndex, DEFAULT_CAND_KEEP, DEFAULT_MAX_ENTRIES, DEFAULT_MAX_SUFFIX,
};

/// 監査するストリーム長 (32K トークン)。
const N: usize = 32_768;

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
/// キー 1 本 + 候補 `cand_keep` 本まで、キーは挿入順キューにもう 1 部。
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

/// `draft` が周期 `cycle` のどこかの連続窓になっているか (周期 <= max_suffix で
/// キーが一意でない場合の不変条件)。
fn is_cycle_window(draft: &[u32], cycle: &[u32]) -> bool {
    if draft.is_empty() || cycle.is_empty() {
        return true;
    }
    (0..cycle.len()).any(|off| {
        draft
            .iter()
            .enumerate()
            .all(|(j, &v)| v == cycle[(off + j) % cycle.len()])
    })
}

/// 本番 (serve_flash) と同じ差分 feed を 1 トークンずつ行い、毎ステップ
/// `offer_draft` 相当の引き当てをする。
fn drive_production_like(d: &mut NgramIndex, toks: &[u32], k: usize) {
    for j in 1..=toks.len() {
        d.feed(&toks[..j]);
        let q0 = toks[j - 1];
        let draft = offer_draft(d, &toks[..j], q0, k, &[], 0.0);
        assert!(draft.len() <= k, "draft が k={k} を超えた: {}", draft.len());
    }
}

// ---------------------------------------------------------------- 反復コード

#[test]
fn repetitive_code_stream_32k_bounded_and_correct() {
    // コードらしい反復 (周期 16)。1 周期が max_suffix + max_draft より長いので
    // 末尾 3 トークンのキーは一意に定まり、継続は周期どおりになる。
    const PERIOD: usize = 16;
    let cycle: Vec<u32> = (0..PERIOD as u32).map(|i| 1_000 + i).collect();
    let toks: Vec<u32> = (0..N).map(|i| cycle[i % PERIOD]).collect();

    let mut d = NgramIndex::new(
        DEFAULT_MAX_SUFFIX,
        DEFAULT_MAX_ENTRIES,
        DEFAULT_CAND_KEEP,
        4,
    );
    drive_production_like(&mut d, &toks, 4);

    assert_eq!(d.fed(), N);
    assert!(d.len() <= DEFAULT_MAX_ENTRIES, "len={}", d.len());
    assert_eq!(d.order_len(), d.len(), "FIFO キューと map が食い違う");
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

    // 末尾の継続は周期どおり (max_draft=4 < PERIOD)。
    let last = N - 1;
    let want: Vec<u32> = (1..=4).map(|j| cycle[(last + j) % PERIOD]).collect();
    assert_eq!(d.draft(&toks, 4), want);
    // q0 込みの経路も同じ (履歴全体をコピーしない)。
    assert_eq!(d.draft_after(&toks[..N - 1], toks[N - 1], 4), want);
    assert_eq!(
        offer_draft(&d, &toks[..N - 1], toks[N - 1], 4, &[], 0.0),
        want
    );
}

// -------------------------------------------------------------------- 乱数

#[test]
fn random_stream_32k_no_panic_bounded_and_order_synced() {
    // 語彙 512 の乱数。32K で約 98K 個のキーが立ち、上限 2048 で追い出しが
    // 何度も起きる。毎ステップ feed + 引き当てをしても panic しないこと。
    let mut rng = lcg(0x9e37_79b9_7f4a_7c15);
    let toks: Vec<u32> = (0..N).map(|_| rng() % 512).collect();
    let cap = 2_048;
    let mut d = NgramIndex::new(3, cap, 8, 4);
    drive_production_like(&mut d, &toks, 4);

    assert_eq!(d.len(), cap, "追い出し後は上限ちょうど: {}", d.len());
    assert_eq!(d.order_len(), d.len(), "FIFO キューが漏れている");
    let fp = d.footprint_bytes();
    assert!(fp <= footprint_bound(3, cap, 8, 4), "footprint={fp}");
    // 追い出しで古いキーは消え、直近のキーは残る (FIFO の向き)。
    assert!(
        d.draft(&toks[..3], 4).is_empty(),
        "先頭のキーが残っている: {:?}",
        d.draft(&toks[..3], 4)
    );
    // 再 feed しても状態は増えない (差分経路。上限は設定値から計算した値)。
    d.feed(&toks);
    assert!(d.len() <= cap);
    assert_eq!(d.order_len(), d.len());
    assert!(
        d.footprint_bytes() <= footprint_bound(3, cap, 8, 4),
        "再 feed 後の footprint={}",
        d.footprint_bytes()
    );
}

// ------------------------------------------------------------------ 周期パターン

#[test]
fn periodic_patterns_32k_draft_is_cycle_window() {
    for &period in &[1usize, 2, 3, 5, 16, 37, 1_000] {
        let cycle: Vec<u32> = (0..period as u32).map(|i| 50 + i).collect();
        let toks: Vec<u32> = (0..N).map(|i| cycle[i % period]).collect();
        let mut d = NgramIndex::new(3, 4_096, 8, 4);
        d.feed(&toks);
        // 2 回目の feed は差分経路 (内容は変わらない)。
        d.feed(&toks);
        assert_eq!(d.fed(), N, "period={period}");
        assert!(d.len() <= 4_096, "period={period} len={}", d.len());
        assert_eq!(d.order_len(), d.len(), "period={period}");
        assert!(
            d.footprint_bytes() <= footprint_bound(3, 4_096, 8, 4),
            "period={period} footprint={}",
            d.footprint_bytes()
        );

        let last = N - 1;
        let draft = d.draft(&toks, 4);
        assert!(draft.len() <= 4, "period={period} draft={draft:?}");
        // 周期が max_draft より長ければ継続は一意 (末尾の次の 4 トークン)。
        if period > 4 {
            let want: Vec<u32> = (1..=4).map(|j| cycle[(last + j) % period]).collect();
            assert_eq!(draft, want, "period={period}");
        }
        // 短い周期ではキーが一意でないので、周期の連続窓であることだけを見る。
        assert!(
            is_cycle_window(&draft, &cycle),
            "period={period} draft={draft:?}"
        );
        // q0 込みの経路も窓のまま。
        let after = d.draft_after(&toks[..N - 1], toks[N - 1], 4);
        assert!(
            is_cycle_window(&after, &cycle),
            "period={period} after={after:?}"
        );
    }
}

// ------------------------------------------------------- O(1) の引き当て

#[test]
fn lookup_is_history_independent_at_32k() {
    // 実装が履歴全体を走査するようになると、末尾 8 トークンだけを渡した
    // 場合と結果がずれる (現状は末尾 max_suffix 個しか見ない)。
    const PERIOD: usize = 37;
    let cycle: Vec<u32> = (0..PERIOD as u32).map(|i| 300 + i).collect();
    let toks: Vec<u32> = (0..N).map(|i| cycle[i % PERIOD]).collect();
    let mut d = NgramIndex::new(3, 100_000, 8, 4);
    d.feed(&toks);

    let mut checked = 0usize;
    for p in (N - 1_000..=N).step_by(37) {
        for q0 in [0u32, 1, 300] {
            let full = d.draft_after(&toks[..p], q0, 4);
            let tail = d.draft_after(&toks[p - 8..p], q0, 4);
            assert_eq!(full, tail, "p={p} q0={q0}");
            checked += 1;
        }
        let full = d.draft(&toks[..p], 4);
        let tail = d.draft(&toks[p - 8..p], 4);
        assert_eq!(full, tail, "p={p}");
        checked += 1;
    }
    assert!(checked > 100, "サンプル数が足りない: {checked}");
}

// ------------------------------------------------------------ 追い出し (FIFO)

#[test]
fn fifo_eviction_32k_keeps_recent_keys() {
    let mut d = NgramIndex::new(3, 64, 8, 4);
    let mut toks = vec![9_001u32, 9_002, 9_003, 9_004];
    d.feed(&toks);
    assert_eq!(d.draft(&[9_001, 9_002, 9_003], 4), vec![9_004]);

    // 別語彙の 32K で押し出す。先頭のキーは最古なので落ちる。
    let mut rng = lcg(7);
    let tail: Vec<u32> = (0..N).map(|_| rng() % 256).collect();
    toks.extend_from_slice(&tail);
    d.feed(&toks);
    assert_eq!(d.len(), 64);
    assert_eq!(d.order_len(), 64, "FIFO キューが漏れている");
    assert!(
        d.draft(&[9_001, 9_002, 9_003], 4).is_empty(),
        "最古のキーが残っている"
    );
    assert!(d.footprint_bytes() <= footprint_bound(3, 64, 8, 4));

    // 縮小 feed でも上限内で、渡した列は登録し直される。
    d.feed(&[9_001, 9_002, 9_003, 9_004, 9_005]);
    assert!(d.len() <= 64);
    assert_eq!(d.order_len(), d.len());
    assert_eq!(d.draft(&[9_001, 9_002, 9_003], 4), vec![9_004, 9_005]);
}

// ------------------------------------------------------------ 退化した設定

#[test]
fn degenerate_configs_32k_never_panic() {
    let mut rng = lcg(0xdead_beef_cafe_f00d);
    let toks: Vec<u32> = (0..N).map(|_| rng() % 1_024).collect();

    // max_suffix = 0: 何も登録しない (引き当ては常に空)。
    let mut zero_suf = NgramIndex::new(0, 4_096, 8, 4);
    zero_suf.feed(&toks);
    assert_eq!(zero_suf.len(), 0);
    assert_eq!(zero_suf.footprint_bytes(), 0);
    assert!(zero_suf.draft(&toks, 4).is_empty());
    assert!(zero_suf.draft_after(&toks, 0, 4).is_empty());

    // max_entries = 0: 何も保持しない。
    let mut zero_cap = NgramIndex::new(3, 0, 8, 4);
    zero_cap.feed(&toks);
    assert_eq!(zero_cap.len(), 0);
    assert_eq!(zero_cap.order_len(), 0);
    assert!(zero_cap.draft(&toks, 4).is_empty());

    // cand_keep = 0: 継続を 1 本も持たない。
    let mut zero_cand = NgramIndex::new(3, 4_096, 0, 4);
    zero_cand.feed(&toks);
    assert_eq!(zero_cand.len(), 0);
    assert!(zero_cand.draft(&toks, 4).is_empty());

    // max_draft = 0: キーは立つが継続が常に空なので引けない。
    let mut zero_draft = NgramIndex::new(3, 4_096, 8, 0);
    zero_draft.feed(&toks);
    assert!(zero_draft.len() <= 4_096);
    assert_eq!(zero_draft.order_len(), zero_draft.len());
    assert!(zero_draft.draft(&toks, 4).is_empty());
    assert!(
        zero_draft.footprint_bytes() <= footprint_bound(3, 4_096, 8, 0),
        "footprint={}",
        zero_draft.footprint_bytes()
    );

    // 最小構成 (1 エントリ・1 候補・draft 1)。上限を超えないこと。
    let mut tiny = NgramIndex::new(1, 1, 1, 1);
    drive_production_like(&mut tiny, &toks, 1);
    assert_eq!(tiny.len(), 1);
    assert_eq!(tiny.order_len(), 1);
    assert!(tiny.footprint_bytes() <= footprint_bound(1, 1, 1, 1));
}

// ------------------------------------------------------ 極端な設定 (溢れ防止)

#[test]
fn pathological_configs_do_not_panic() {
    let toks: Vec<u32> = (0..64).map(|i| (i % 7) as u32).collect();

    // max_draft = usize::MAX: feed の `i + max_draft` が溢れない。
    let mut big_draft = NgramIndex::new(3, 256, 4, usize::MAX);
    big_draft.feed(&toks);
    assert_eq!(big_draft.fed(), 64);
    let draft = big_draft.draft(&toks, usize::MAX);
    assert!(
        !draft.is_empty() && draft.len() <= toks.len(),
        "draft={draft:?}"
    );

    // max_suffix = usize::MAX: draft_after の `with_capacity` が
    // capacity overflow で panic しない。
    let mut big_suffix = NgramIndex::new(usize::MAX, 256, 4, 4);
    big_suffix.feed(&toks);
    assert!(big_suffix.len() <= 256);
    assert!(big_suffix.draft(&toks, 4).len() <= 4);
    let after = big_suffix.draft_after(&toks, 0, 4);
    assert!(after.len() <= 4);
    let after = big_suffix.draft_after(&[], 0, 4);
    assert!(after.len() <= 4);

    // k = usize::MAX でも draft は max_draft で切れる。
    let mut normal = NgramIndex::new(3, 256, 4, 4);
    normal.feed(&toks);
    assert!(normal.draft(&toks, usize::MAX).len() <= 4);
    assert!(normal.draft_after(&toks, 0, usize::MAX).len() <= 4);
}

// ------------------------------------------------- O(n^2) 暴走のカナリア

#[test]
fn incremental_feed_32k_is_not_quadratic() {
    // 32K ステップの差分 feed + 引き当て。O(n^2) なら桁が変わるので、
    // 暴走検知のカナリアとして 10 秒を置く (性能の主張ではない。実測は
    // REPORT_P2462.md を参照)。
    let mut rng = lcg(11);
    let toks: Vec<u32> = (0..N).map(|_| rng() % 4_096).collect();
    let mut d = NgramIndex::new(
        DEFAULT_MAX_SUFFIX,
        DEFAULT_MAX_ENTRIES,
        DEFAULT_CAND_KEEP,
        4,
    );
    let t0 = Instant::now();
    for j in 1..=N {
        d.feed(&toks[..j]);
        let _ = d.draft_after(&toks[..j], 0, 4);
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "32K 差分 feed が {elapsed:?} かかった (O(n^2) の疑い)"
    );
    assert!(d.len() <= DEFAULT_MAX_ENTRIES);
}
