//! task 1894: 投機的デコード用 n-gram 辞書 (`spec_ngram`) の draft 長・重複境界・
//! 空履歴まわりを公開 API (`NgramIndex` / `offer_draft`) 越しに固定する。
//!
//! 何を見ているか:
//! - 空の履歴 (未 feed・空 feed) はどの `k` でも空 draft。
//! - n-gram 次数より短い履歴と、次数ちょうどの履歴 (`max_suffix` 長) の境界。
//! - 周期パターン `[1,2,3,1,2,3,...]` の draft が次の周期の前置きになること。
//! - draft 長のクランプ (`k = 0` / `k = 1` / `k` > 残り履歴 / `max_draft`)。
//! - 重複 n-gram の優先 (最長 suffix 優先・同一キーでは最新候補優先)。
//! - 大きなトークン ID (`u32::MAX` 近辺) と `k = usize::MAX`。
//! - draft 出力が決定的で、返り値の変更が辞書状態に影響しないこと。
//!
//! 期待値はすべて手計算した固定値。CPU のみ・単スレッド・決定論的。GPU / CUDA /
//! ファイル / 環境変数は触らない。

use denno_engine::spec_ngram::{offer_draft, NgramIndex};

/// テスト用の短い名前 (引数は `NgramIndex::new` と同じ順)。
fn idx(max_suffix: usize, max_entries: usize, cand_keep: usize, max_draft: usize) -> NgramIndex {
    NgramIndex::new(max_suffix, max_entries, cand_keep, max_draft)
}

// ------------------------------------------------------------ 空の履歴

#[test]
fn empty_history_returns_empty_for_every_k() {
    let d = idx(3, 100, 8, 4);
    // 未 feed の辞書は、どの k でも空 (通常 decode にフォールバック)。
    for k in [0usize, 1, 3, 4, 100, usize::MAX] {
        assert!(d.draft(&[], k).is_empty(), "空履歴 k={k}");
    }
    // 履歴を渡しても未登録なら空。
    assert!(d.draft(&[1, 2, 3], 4).is_empty(), "未 feed の履歴");
    // offer_draft も空 (min_p を掛けても変わらない)。
    let logits = [0.0f32; 4];
    assert!(offer_draft(&d, &[], 7, 4, &logits, 0.0).is_empty());
    assert!(offer_draft(&d, &[], 7, 4, &logits, 0.9).is_empty());
    assert!(offer_draft(&d, &[1, 2], 3, 4, &logits, 0.0).is_empty());
}

#[test]
fn empty_feed_keeps_history_empty() {
    let mut d = idx(3, 100, 8, 4);
    d.feed(&[]);
    d.feed(&[]);
    assert_eq!(d.fed(), 0, "空 feed は fed を進めない");
    assert!(d.is_empty(), "空 feed はエントリを作らない");
    for k in [0usize, 1, 4] {
        assert!(d.draft(&[], k).is_empty(), "空 feed 後の k={k}");
    }
}

// ----------------------------------------- 次数より短い履歴 / 次数ちょうど

#[test]
fn history_shorter_than_order_grows_incrementally() {
    // max_suffix=5 に対し履歴は 2→3→4 トークンと短いまま。
    let mut d = idx(5, 100, 8, 4);
    d.feed(&[1, 2]);
    // i=1 で作れる suffix は長さ 1 だけ: [1] -> [2]。
    assert_eq!(d.draft(&[1], 4), vec![2]);
    assert!(d.draft(&[1, 2], 4).is_empty(), "2-gram は未登録");

    // 差分 feed で i=2 の suffix ([1,2], [2]) が増える。
    d.feed(&[1, 2, 3]);
    assert_eq!(d.draft(&[1, 2], 4), vec![3], "2-gram で引ける");
    // task 1637: 差分 feed は前回の末尾位置を登録し直し、切れていた短い継続
    // ([2]) を同じ位置のまま伸びた継続 ([2,3]) へ置き換える。draft は長い方を返す。
    assert_eq!(d.draft(&[1], 4), vec![2, 3], "[1] の継続は伸びる");
    assert_eq!(d.draft(&[2], 4), vec![3]);

    // i=3 で 3-gram が増えるが、次数 5 にはまだ届かない。
    // [1,2] の継続も同じ規則で [3] -> [3,4] に伸びる (先頭は不変)。
    d.feed(&[1, 2, 3, 4]);
    assert_eq!(d.draft(&[1, 2, 3], 4), vec![4]);
    assert_eq!(d.draft(&[1, 2], 4), vec![3, 4], "既存の継続は先頭を保って伸びる");
    assert!(d.draft(&[1, 2, 3, 4], 4).is_empty(), "4-gram は未登録");
}

#[test]
fn history_exactly_order_length_boundary() {
    // max_suffix=3、履歴はちょうど 3 トークン。末尾 3-gram はキーにならない。
    let mut d = idx(3, 100, 8, 4);
    d.feed(&[10, 20, 30]);
    // i=1: [10] -> [20,30] / i=2: [10,20] -> [30], [20] -> [30]。
    assert!(
        d.draft(&[10, 20, 30], 4).is_empty(),
        "次数ちょうどの末尾は未登録"
    );
    assert_eq!(d.draft(&[10, 20], 4), vec![30]);

    // 1 トークン伸ばすと 3-gram が登録され、次数ちょうどで引ける。
    d.feed(&[10, 20, 30, 40]);
    assert_eq!(d.draft(&[10, 20, 30], 4), vec![40], "最長 3-gram 一致");
    assert_eq!(d.draft(&[10, 20, 30], 1), vec![40]);
    assert!(d.draft(&[10, 20, 30], 0).is_empty(), "k=0");
    // 新しい末尾 [10,20,30,40] 自体は継続を持たない。
    assert!(d.draft(&[10, 20, 30, 40], 4).is_empty());
}

// ---------------------------------------------------------- 周期パターン

#[test]
fn cyclic_pattern_drafts_next_cycle_prefix() {
    // [1,2,3] を 4 周期 = 12 トークン。
    let mut d = idx(3, 100, 8, 4);
    let seq: Vec<u32> = (0..4).flat_map(|_| [1u32, 2, 3]).collect();
    d.feed(&seq);

    assert_eq!(d.draft(&[1, 2, 3], 4), vec![1, 2, 3], "3-gram で次周期");
    assert_eq!(d.draft(&[2, 3], 4), vec![1, 2, 3], "2-gram でも同周期");
    assert_eq!(d.draft(&[3, 1], 4), vec![2, 3], "残り履歴で切れる");

    // 決定論: 同じ入力の draft は毎回同じ。
    let a = d.draft(&[1, 2, 3], 4);
    let b = d.draft(&[1, 2, 3], 4);
    assert_eq!(a, b, "同じ入力は同じ出力");

    // offer_draft も q0 を足した末尾で同じ継続を返す。
    let logits = [0.0f32; 8];
    assert_eq!(offer_draft(&d, &[1, 2], 3, 4, &logits, 0.0), vec![1, 2, 3]);
}

// ------------------------------------------------------ draft 長のクランプ

#[test]
fn draft_k_clamps_zero_one_and_beyond_candidate() {
    let mut d = idx(2, 100, 8, 4);
    let seq: Vec<u32> = (0..2).flat_map(|_| [1u32, 2, 3, 4, 5, 6]).collect();
    d.feed(&seq);
    let full = d.draft(&[1, 2], 100);
    assert_eq!(full, vec![3, 4, 5, 6], "max_draft=4 で切れる");

    assert!(d.draft(&[1, 2], 0).is_empty(), "k=0 は常に空");
    assert_eq!(d.draft(&[1, 2], 1), vec![3], "k=1 は先頭 1 個");
    assert_eq!(d.draft(&[1, 2], 4), full, "k=候補長ちょうど");
    assert_eq!(d.draft(&[1, 2], 5), full, "k>候補長でも伸びない");
    assert_eq!(d.draft(&[1, 2], usize::MAX), full, "k=usize::MAX でも同じ");
}

#[test]
fn draft_clamps_to_remaining_history() {
    // 末尾に近い suffix は継続が残り履歴で切り詰められる。
    let mut d = idx(3, 100, 8, 4);
    d.feed(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(d.draft(&[5], 100), vec![6], "残り 1 トークン");
    assert_eq!(d.draft(&[4], 100), vec![5, 6], "残り 2 トークン");
    assert_eq!(d.draft(&[3], 100), vec![4, 5, 6], "残り 3 トークン");
    assert_eq!(d.draft(&[2], 100), vec![3, 4, 5, 6], "max_draft=4 で頭打ち");

    // max_draft=1 は候補を 1 個に抑える。
    let mut one = idx(3, 100, 8, 1);
    one.feed(&[1, 2, 3, 4]);
    assert_eq!(one.draft(&[1], 100), vec![2]);
    assert_eq!(one.draft(&[1, 2], 100), vec![3]);

    // max_draft=0 は何も引けない。
    let mut zero = idx(3, 100, 8, 0);
    zero.feed(&[1, 2, 3, 4]);
    assert!(zero.draft(&[1], 100).is_empty());
    assert!(offer_draft(&zero, &[], 1, 4, &[0.0f32; 8], 0.0).is_empty());
}

// ---------------------------------------------------- 重複 n-gram の優先

#[test]
fn most_recent_candidate_wins_for_same_key() {
    // suffix [5,6] が 2 回出現し、継続が異なる。最新の継続が選ばれる。
    let mut d = idx(2, 100, 8, 4);
    d.feed(&[5, 6, 7, 8, 5, 6, 9]);
    // i=2: [5,6] -> [7,8] / i=6: [5,6] -> [9] が最新。
    assert_eq!(d.draft(&[5, 6], 4), vec![9], "最新の候補が勝つ");
    // [6] も i=2 -> [7,8]、i=6 -> [9] で最新が勝つ。
    assert_eq!(d.draft(&[6], 4), vec![9]);
    // 一度きりの [8] は古い継続のまま。
    assert_eq!(d.draft(&[8], 4), vec![5, 6, 9]);
}

#[test]
fn longest_suffix_match_has_priority_over_shorter() {
    // max_suffix=2。2-gram と 1-gram の両方が引けるとき、2-gram が勝つ。
    let mut d = idx(2, 100, 8, 4);
    d.feed(&[1, 2, 3, 1, 2]);
    // 2-gram [1,2] -> [3,1,2] (i=2)。
    assert_eq!(d.draft(&[1, 2], 4), vec![3, 1, 2], "最長 suffix 優先");
    // 1-gram [1] の最新継続は [2] (i=4)。2-gram がある限りこちらは使われない。
    assert_eq!(d.draft(&[1], 4), vec![2]);
    // 2-gram が無い履歴は 1-gram にフォールバックする。
    assert_eq!(d.draft(&[9, 2], 4), vec![3, 1, 2], "2-gram 無し→1-gram");
    assert_eq!(d.draft(&[9, 2], 1), vec![3]);
}

// ------------------------------------------------------ 大きなトークン ID

#[test]
fn large_token_ids_are_preserved_verbatim() {
    // u32::MAX 近辺を suffix にも継続にも使う。
    let mut d = idx(3, 100, 8, 4);
    let max = u32::MAX;
    d.feed(&[max, 1, max - 1, max, 1, 42]);
    // i=2: [max,1] -> [max-1,max,42] / i=5: [max,1] -> [42] が最新。
    assert_eq!(d.draft(&[max, 1], 4), vec![42]);
    // i=1: [max] -> [1,max-1,max] / i=5: [max] -> [1,42] が最新。
    assert_eq!(d.draft(&[max], 4), vec![1, 42]);
    // 大きな ID の 3-gram 一致。
    assert_eq!(d.draft(&[max, 1, max - 1], 4), vec![max, 1, 42]);
    // k を極端にしても値はそのまま (usize の桁溢れなし)。
    assert_eq!(d.draft(&[max, 1, max - 1], usize::MAX), vec![max, 1, 42]);
}

#[test]
fn zero_token_ids_are_valid_keys() {
    let mut d = idx(2, 100, 8, 4);
    d.feed(&[0, 0, 0, 0]);
    // 2-gram [0,0] の最新継続は [0] (i=3)。1-gram [0] も最新は [0]。
    assert_eq!(d.draft(&[0, 0], 4), vec![0]);
    assert_eq!(d.draft(&[0], 4), vec![0]);
}

// ------------------------------------------- 決定論・返り値の独立性 (no copy)

#[test]
fn draft_is_deterministic_and_returns_independent_vec() {
    let mut d = idx(2, 100, 8, 4);
    d.feed(&[1, 2, 3, 4, 1, 2, 3, 4]);
    let (len, fed) = (d.len(), d.fed());

    let first = d.draft(&[1, 2], 4);
    assert_eq!(first, vec![3, 4]);

    // 返り値を書き換えても辞書と後続の draft は影響を受けない。
    let mut scratch = d.draft(&[1, 2], 4);
    scratch[0] = 999;
    scratch.push(0);
    assert_eq!(d.draft(&[1, 2], 4), first, "返り値は内部状態を共有しない");

    // draft は辞書を変更しない。
    assert_eq!(d.len(), len, "draft はエントリを増減しない");
    assert_eq!(d.fed(), fed, "draft は fed を動かさない");
    // offer_draft も同様に状態を変えない。
    let _ = offer_draft(&d, &[1], 2, 4, &[0.0f32; 8], 0.5);
    assert_eq!(d.len(), len);
    assert_eq!(d.fed(), fed);
    assert_eq!(d.draft(&[1, 2], 4), first);
}

#[test]
fn shrink_feed_rebaseline_keeps_existing_entries() {
    let mut d = idx(2, 100, 8, 4);
    d.feed(&[1, 2, 3, 4]);
    assert_eq!(d.fed(), 4);
    let before = d.draft(&[1, 2], 4);
    assert_eq!(before, vec![3, 4]);

    // 短い列を渡すと基準点は 0 に戻るが、既存エントリは残り fed も後退しない。
    d.feed(&[1, 2]);
    assert_eq!(d.fed(), 4, "fed は単調 (後退しない)");
    assert_eq!(d.draft(&[1, 2], 4), before, "既存の継続は保たれる");

    // さらに伸ばすと差分だけ登録され、辞書は壊れない。既存エントリは
    // 伸びた継続へ置き換わる (task 1637 の差分 feed 規則) が、先頭の並びは保たれる。
    d.feed(&[1, 2, 3, 4, 5]);
    assert_eq!(d.fed(), 5);
    assert_eq!(d.draft(&[4], 4), vec![5]);
    let after = d.draft(&[1, 2], 4);
    assert_eq!(after, vec![3, 4, 5], "既存の継続が伸びた継続へ置換される");
    assert_eq!(
        &after[..before.len()],
        before.as_slice(),
        "伸びても先頭 (既存の並び) は不変"
    );
}
