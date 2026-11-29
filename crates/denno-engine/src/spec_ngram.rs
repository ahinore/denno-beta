//! P109: n-gram 投機的デコード (prompt-lookup) 用の辞書。
//!
//! コンテキスト + 生成済みトークンから「末尾の suffix で始まる継続」を引く。
//! トークンは [`u32`] で扱う (日本語のマルチバイト文字がトークン境界で
//! 分断されても辞書は壊れない — テキストには触らない)。
//!
//! 登録は「位置 i の suffix (長さ 1..=max_suffix) → 位置 i からの継続列
//! (最大 [`Self::max_draft`] トークン)」。同じキーに同じ継続が再度出現したら
//! 末尾へ移動する (最新の継続ほど draft に採用されやすい)。
//!
//! 上限: エントリ (キー) 数 [`Self::max_entries`] を超えたら**挿入順**で
//! 先頭から落とす (FIFO 駆逐。キーの再出現で順序を更新しない — decode
//! ステップごとに 3 回の登録しか起きないので O(1) を保つ)。
//! 1 キーの候補数は [`Self::cand_keep`] まで (古いものから落とす)。
//!
//! 引き当てのコストは [`Self::draft`] / [`Self::draft_after`] とも
//! `max_suffix` 回のハッシュ参照で頭打ち (履歴長に依存しない)。
//! [`offer_draft`] は履歴全体をコピーしない [`Self::draft_after`] を使う
//! (16K 文脈でも 1 ステップあたり `max_suffix` 個の u32 しか触らない)。
//!
//! 差分 feed: 直前の feed の末尾は継続列が `max_draft` に満たない (切れて
//! いる) ので、次の feed でその位置を登録し直す。切れた短い継続が伸びた
//! 継続の接頭辞なら、同じ位置のまま長い方に置き換える (候補の順序 = 出現
//! 位置の順序は変えない)。

use std::collections::{HashMap, VecDeque};

/// suffix の最長 (既定 3。PLE の ngram_size と同じ値に合わせた)。
pub const DEFAULT_MAX_SUFFIX: usize = 3;
/// エントリ (キー) 数の上限 (既定 10 万。タスクの指示値)。
pub const DEFAULT_MAX_ENTRIES: usize = 100_000;
/// 1 キーあたり保持する継続候補の数。
pub const DEFAULT_CAND_KEEP: usize = 8;

/// n-gram 辞書 (コンテキスト + 生成済みトークンの suffix → 継続)。
#[derive(Debug)]
pub struct NgramIndex {
    /// suffix (古い順) → 継続候補 (新しいほど末尾)。
    map: HashMap<Box<[u32]>, VecDeque<Box<[u32]>>>,
    /// 挿入順のキー列 (駆逐は先頭から)。
    order: VecDeque<Box<[u32]>>,
    /// suffix の最長。
    max_suffix: usize,
    /// エントリ数の上限。
    max_entries: usize,
    /// 1 キーの候補保持数。
    cand_keep: usize,
    /// 継続列の最大長 (draft の最大長)。
    max_draft: usize,
    /// feed 済みトークン数 (差分 feed の重複登録を防ぐ)。
    fed: usize,
}

impl Default for NgramIndex {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_SUFFIX,
            DEFAULT_MAX_ENTRIES,
            DEFAULT_CAND_KEEP,
            4,
        )
    }
}

impl NgramIndex {
    /// 上限を明示して作る。`max_draft` は継続列の最大長 (draft の k)。
    ///
    /// `max_suffix == 0` / `max_entries == 0` / `max_draft == 0` はエラーではなく
    /// 「何も引けない辞書」になる (draft は常に空 = 通常 decode にフォールバック)。
    pub fn new(max_suffix: usize, max_entries: usize, cand_keep: usize, max_draft: usize) -> Self {
        NgramIndex {
            map: HashMap::new(),
            order: VecDeque::new(),
            max_suffix,
            max_entries,
            cand_keep,
            max_draft,
            fed: 0,
        }
    }

    /// 現在のエントリ (キー) 数。
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// feed 済みトークン数 (テスト・診断用)。
    pub fn fed(&self) -> usize {
        self.fed
    }

    /// 辞書が保持しているデータ量の推定 (バイト)。
    ///
    /// 数えるのはキー・継続候補のトークン列 (`u32` x 個) と `Box<[u32]>` の
    /// ヒープヘッダ相当だけで、`HashMap` のバケット / `VecDeque` の余剰容量は
    /// 含まない。上限の監査用 (P2462): エントリ数が `max_entries` 以下なら
    /// この値は `max_entries` に比例した定数で頭打ちになる。
    pub fn footprint_bytes(&self) -> usize {
        /// `Box<[u32]>` 1 本あたりのヒープヘッダの推定値。
        const BOX_OVERHEAD: usize = 16;
        let mut bytes = 0usize;
        for (key, cands) in &self.map {
            bytes += key.len() * 4 + BOX_OVERHEAD;
            bytes += cands.len() * BOX_OVERHEAD;
            for c in cands {
                bytes += c.len() * 4;
            }
        }
        // `order` は map と同じキーをもう 1 部持つ (挿入順 FIFO 用)。
        for key in &self.order {
            bytes += key.len() * 4 + BOX_OVERHEAD;
        }
        bytes
    }

    /// 挿入順 FIFO のキュー長 (テスト・診断用)。`len()` と一致するのが不変条件。
    pub fn order_len(&self) -> usize {
        self.order.len()
    }

    /// トークン列を登録する。
    ///
    /// 初回は全体を、以降は追加分だけを渡すのを想定する。`toks` が既に
    /// feed 済みと同じ長さなら末尾の切れた位置を登録し直すだけで内容は変わらない。
    /// **途中を飛ばした feed** (前回より短い列から長い列への切り替え) も安全側で
    /// 全体を登録し直す (重複登録は「末尾への移動」になるだけなので辞書の意味は
    /// 変わらない)。
    pub fn feed(&mut self, toks: &[u32]) {
        // 差分の起点。直前の feed の末尾は継続列が `max_draft` に満たない
        // (切れている) ので、その位置だけ戻って登録し直す。位置は昇順のまま
        // なので「最新の候補が末尾」の不変条件を保つ。縮んだら全体を見直す
        // (fed は末尾へ進むだけ)。
        let start = if toks.len() >= self.fed {
            self.fed.saturating_sub(self.max_draft.saturating_sub(1))
        } else {
            0
        };
        for i in start..toks.len() {
            let n = self.max_suffix.min(i);
            // suffix の長さが長い順に登録 (draft は最長一致から引くため)。
            for s in 1..=n {
                let key = toks[i - s..i].to_vec().into_boxed_slice();
                // `max_draft` は設定値なので、極端な値でも加算で溢れないようにする
                // (P2462: `usize::MAX` 近傍の `max_draft` で debug build が panic した)。
                let end = i.saturating_add(self.max_draft).min(toks.len());
                let cont = toks[i..end].to_vec().into_boxed_slice();
                self.insert(key, cont);
            }
        }
        self.fed = self.fed.max(toks.len());
    }

    /// キーに継続候補を 1 件登録する (重複は末尾へ移動、切れた短い候補は
    /// 同じ位置のまま伸びた継続へ置換)。
    fn insert(&mut self, key: Box<[u32]>, cont: Box<[u32]>) {
        if self.cand_keep == 0 {
            return;
        }
        match self.map.get_mut(&key) {
            Some(cands) => {
                // 同じ継続が既にあれば末尾へ移動 (最新化)。無ければ push。
                if let Some(pos) = cands.iter().position(|c| c == &cont) {
                    let c = cands.remove(pos).expect("pos は有効");
                    cands.push_back(c);
                    return;
                }
                // 切れていた短い継続 (差分 feed の末尾) が伸びた継続の接頭辞なら、
                // **同じ位置のまま**長い方に置き換える (候補の順序 = 出現位置の
                // 順序を保つ。draft は min(len, k) しか使わないので長い方が
                // 常に同等以上。照合は貪欲なので出力は不変)。
                if let Some(pos) = cands
                    .iter()
                    .position(|c| c.len() < cont.len() && cont.starts_with(c))
                {
                    cands[pos] = cont;
                    return;
                }
                if cands.len() >= self.cand_keep {
                    cands.pop_front();
                }
                cands.push_back(cont);
            }
            None => {
                // 上限に達していたら最古のキーを落とす (挿入順 FIFO)。
                while self.map.len() >= self.max_entries {
                    let Some(oldest) = self.order.pop_front() else {
                        self.map.clear();
                        break;
                    };
                    self.map.remove(&oldest);
                }
                if self.map.len() < self.max_entries {
                    let mut cands = VecDeque::with_capacity(1);
                    cands.push_back(cont);
                    self.map.insert(key.clone(), cands);
                    self.order.push_back(key);
                }
            }
        }
    }

    /// 末尾の suffix で引いて draft トークン列 (最大 `k` 個) を返す。
    ///
    /// 最長一致 (`min(max_suffix, toks.len())`) から短くして探し、最初に見つかった
    /// キーの**最新の候補** (末尾) から最大 `k` トークンを返す。どの長さでも
    /// 見つからなければ空 (呼び出し側は通常 decode にフォールバックする)。
    ///
    /// コストは `max_suffix` 回のハッシュ参照 (履歴長に依存しない)。
    pub fn draft(&self, toks: &[u32], k: usize) -> Vec<u32> {
        if k == 0 || self.max_draft == 0 {
            return Vec::new();
        }
        let n = self.max_suffix.min(toks.len());
        for s in (1..=n).rev() {
            let key = &toks[toks.len() - s..];
            if let Some(draft) = self.lookup(key, k) {
                return draft;
            }
        }
        Vec::new()
    }

    /// `confirmed` の直後に `q0` を置いた列の末尾で引く (task 1637)。
    ///
    /// [`Self::draft`] に `confirmed ++ [q0]` を渡すのと結果は同じだが、
    /// 履歴全体をコピーしない。触るのは末尾 `max_suffix` 個のトークンだけ
    /// なので、16K 文脈でも 1 回のコストは履歴長に依存しない。
    pub fn draft_after(&self, confirmed: &[u32], q0: u32, k: usize) -> Vec<u32> {
        if k == 0 || self.max_draft == 0 || self.max_suffix == 0 {
            return Vec::new();
        }
        // 論理列 = confirmed ++ [q0]。長さは confirmed.len() + 1。
        let n = self.max_suffix.min(confirmed.len() + 1);
        // 容量は実際に使う長さ `n` で取る (`max_suffix` は設定値なので、
        // 極端な値で `with_capacity` が capacity overflow にならないようにする。
        // P2462 の監査で `max_suffix = usize::MAX` の panic を検出した)。
        let mut key: Vec<u32> = Vec::with_capacity(n);
        for s in (1..=n).rev() {
            key.clear();
            // 末尾 s 個のうち、最後の 1 個が q0、残り s-1 個が confirmed の末尾。
            let take = s - 1;
            key.extend_from_slice(&confirmed[confirmed.len() - take..]);
            key.push(q0);
            if let Some(draft) = self.lookup(&key, k) {
                return draft;
            }
        }
        Vec::new()
    }

    /// `key` の最新の非空候補から最大 `k` トークンを返す。
    fn lookup(&self, key: &[u32], k: usize) -> Option<Vec<u32>> {
        let cands = self.map.get(key)?;
        // 最新の候補から (末尾)。空の継続は飛ばす (feed の末尾位置は
        // 継続がまだ無い — 登録はされるが 0 長)。
        for c in cands.iter().rev() {
            if !c.is_empty() {
                let take = c.len().min(k);
                return Some(c[..take].to_vec());
            }
        }
        None
    }
}

/// serve の spec ステップが draft 候補を 1 個作るところ (task 112)。
///
/// - 辞書は「`q0` を含む末尾」で引く。engine 側の `spec_verify` は `q0` を
///   先に 1 トークン食い、`draft[0]` を「`q0` の**次**の位置」の貪欲予測と
///   照合する。`q0` を含めないで引くと、継続の先頭 (＝ `q0` スロットの
///   トークンそのもの) が `draft[0]` になり、パターンが繰り返しているときほど
///   最初の照合で必ず壊れる (task 112 の accept=0 の原因。旧 serve 配線)。
/// - `min_p > 0.0` のとき、候補の先頭トークンの softmax 確率 (現在の
///   `logits`、＝ `q0` スロットの分布) が閾値未満なら draft を出さない
///   (空を返す)。`DENNO_SPEC_MIN_P` 相当。既定 0 は無効で、softmax も
///   計算しない。候補の生成だけに効く (照合・feed・モデル状態には触れない)。
///
/// `confirmed` は確定済みトークン列 (prompt + 生成済み)、`q0` は直前の
/// logits の argmax で**まだ食っていない**次のトークン。
pub fn offer_draft(
    idx: &NgramIndex,
    confirmed: &[u32],
    q0: u32,
    k: usize,
    logits: &[f32],
    min_p: f32,
) -> Vec<u32> {
    // task 1637: 履歴全体 (16K トークンでも) をコピーしない。触るのは末尾
    // `max_suffix` 個だけ (旧実装は `confirmed ++ [q0]` を毎ステップ確保していた)。
    let draft = idx.draft_after(confirmed, q0, k);
    if draft.is_empty() || min_p <= 0.0 {
        return draft;
    }
    let i = draft[0] as usize;
    if i >= logits.len() {
        return draft;
    }
    // softmax の 1 要素ぶん (max 引きで exp のオーバーフローを避ける)。
    let mut max = f32::NEG_INFINITY;
    for &v in logits {
        if v > max {
            max = v;
        }
    }
    let mut total = 0.0f32;
    for &v in logits {
        total += (v - max).exp();
    }
    let p = (logits[i] - max).exp() / total;
    if p < min_p {
        Vec::new()
    } else {
        draft
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idx(max_suffix: usize, entries: usize, cand: usize, max_draft: usize) -> NgramIndex {
        NgramIndex::new(max_suffix, entries, cand, max_draft)
    }

    #[test]
    fn feed_then_draft_returns_continuation() {
        let mut d = idx(3, 100, 8, 4);
        d.feed(&[10, 11, 12, 13, 14, 15]);
        // 末尾 [13,14,15] の継続は存在しない (13 以降が末尾) → 14 の suffix
        // [11,12,13] の継続はあるが現在の末尾は [13,14,15]。
        // 現在末尾 [13,14,15] に一致するキーは無いので draft は空。
        assert!(d.draft(&[10, 11, 12, 13, 14, 15], 4).is_empty());
        // [14,15] だけでも無い (2 トークンの suffix として登録されていない末尾)。
        assert!(d.draft(&[10, 11, 12, 13, 14, 15], 4).is_empty());
    }

    #[test]
    fn repeated_pattern_gives_long_draft() {
        let mut d = idx(3, 100, 8, 4);
        let toks: Vec<u32> = (0..12).map(|i| (i % 5) as u32).collect();
        d.feed(&toks);
        let draft = d.draft(&toks, 4);
        // 末尾 3 トークンは [4,0,1] だが、このキーは登録されていない (キーは
        // 位置 i の手前まで)。次に長い s=2 の [0,1] で引け、継続は [2,3,4,0]。
        assert_eq!(draft, vec![2, 3, 4, 0], "{draft:?}");
    }

    #[test]
    fn falls_back_to_shorter_suffix() {
        let mut d = idx(3, 100, 8, 4);
        // 末尾 [41,42] は 1 回しか出ないが [42] の継続なら引ける。
        d.feed(&[7, 8, 41, 42, 9, 7, 8, 43]);
        // suffix [41,42] は位置 i=4 でキーとして登録されている (cont = [9,7,8,43])。
        let draft = d.draft(&[41, 42], 4);
        assert_eq!(draft, vec![9, 7, 8, 43], "{draft:?}");
    }

    #[test]
    fn latest_candidate_wins() {
        let mut d = idx(1, 100, 4, 2);
        d.feed(&[1, 100, 2, 1, 200, 3, 1, 100, 5]);
        // suffix [1] の継続は [100,2] → [200,3] → [100,5] の順。最新は [100,5]。
        let draft = d.draft(&[1], 2);
        assert_eq!(draft, vec![100, 5], "{draft:?}");
        // 3 回目の [1,100,..] で [100] の継続が [5] に更新される。
        let draft = d.draft(&[100], 1);
        assert_eq!(draft, vec![5], "{draft:?}");
    }

    #[test]
    fn fifo_eviction_drops_oldest_entry() {
        let mut d = idx(1, 3, 1, 1);
        d.feed(&[1, 10, 2, 20, 3, 30, 4]);
        // キーは全位置に登録されるので、max_draft=1 では駆逐が速く進む。
        d.feed(&[1, 10, 2, 20, 3, 30, 4, 40, 5]);
        assert_eq!(d.len(), 3, "エントリ上限 3");
        assert!(d.draft(&[1], 1).is_empty(), "最古の [1] は落ちている");
        assert!(d.draft(&[2], 1).is_empty(), "[2] も落ちている");
        assert_eq!(d.draft(&[30], 1), vec![4]);
        assert_eq!(d.draft(&[4], 1), vec![40]);
    }

    #[test]
    fn candidate_keep_limits_per_key() {
        let mut d = idx(1, 100, 2, 1);
        d.feed(&[1, 10, 1, 11, 1, 12, 1, 13]);
        // suffix [1] の候補は [11] と [13] だけ (cand_keep=2、古い [10] と [12] は落ちる)。
        let draft = d.draft(&[1], 1);
        assert_eq!(draft, vec![13], "{draft:?}");
    }

    #[test]
    fn big_u32_tokens_do_not_corrupt() {
        // 日本語トークン相当の大きな ID (u32 全域) でも辞書は壊れない。
        let big: Vec<u32> = [4_294_967_295u32, 100_000, 65_536, 4_294_967_294, 1, 2]
            .iter()
            .copied()
            .chain([4_294_967_295u32, 100_000, 65_536].iter().copied())
            .collect();
        let mut d = idx(3, 100, 4, 3);
        d.feed(&big);
        let draft = d.draft(&big, 3);
        assert_eq!(draft, vec![4_294_967_294, 1, 2], "{draft:?}");
    }

    #[test]
    fn empty_and_degenerate_configs_return_empty_draft() {
        #[allow(unused_mut)]
        let mut d = idx(3, 100, 4, 4);
        assert!(d.draft(&[], 4).is_empty(), "空トークン列");
        let mut zero = idx(0, 100, 4, 4);
        zero.feed(&[1, 2, 3, 4]);
        assert!(zero.draft(&[1, 2, 3, 4], 4).is_empty(), "max_suffix=0");
        let mut nocont = idx(3, 100, 4, 0);
        nocont.feed(&[1, 2, 3, 4]);
        assert!(nocont.draft(&[1, 2, 3, 4], 4).is_empty(), "max_draft=0");
        let mut nocand = idx(3, 100, 0, 4);
        nocand.feed(&[1, 2, 3, 4]);
        assert!(nocand.draft(&[1, 2, 3, 4], 4).is_empty(), "cand_keep=0");
    }

    #[test]
    fn shrink_feed_resets_baseline() {
        let mut d = idx(2, 100, 4, 2);
        d.feed(&[1, 2, 3, 4]);
        let fed1 = d.fed();
        // 短い列を渡す (呼び出し側の誤用に相当)。全体を見直して fed は進む。
        d.feed(&[1, 2]);
        assert!(d.fed() >= fed1);
        assert_eq!(d.draft(&[1, 2], 2), vec![3, 4]);
    }

    /// task 1637: `draft_after` は `confirmed ++ [q0]` を `draft` に渡すのと
    /// 同じ結果で、履歴長に依存しない (履歴全体をコピーしない)。
    #[test]
    fn draft_after_matches_draft_with_appended_q0() {
        // 決定的な擬似乱数 (LCG)。環境やハッシュ順に依存しない。
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        for (suf, keep, draft_len) in [(1usize, 1usize, 1usize), (3, 4, 8), (4, 16, 3)] {
            for trial in 0..40usize {
                let n = (trial % 7) * 3;
                let toks: Vec<u32> = (0..n).map(|_| next() % 5).collect();
                let mut d = idx(suf, 100, keep, draft_len);
                d.feed(&toks);
                for q in 0..5u32 {
                    let k = (trial % 5) + 1;
                    let mut key = toks.clone();
                    key.push(q);
                    assert_eq!(
                        d.draft_after(&toks, q, k),
                        d.draft(&key, k),
                        "suf={suf} keep={keep} draft={draft_len} toks={toks:?} q={q} k={k}"
                    );
                }
            }
        }
    }

    /// task 1637: 差分 feed で切れていた末尾の継続が伸びる。古い短い候補は
    /// 残さない (残すと draft が途中で切れる)。
    #[test]
    fn incremental_feed_extends_tail_continuation() {
        let mut d = idx(2, 100, 8, 4);
        d.feed(&[7, 8, 9]);
        assert_eq!(d.draft(&[7, 8], 4), vec![9], "まだ 1 トークンしか無い");
        d.feed(&[7, 8, 9, 10, 11]);
        assert_eq!(d.draft(&[7, 8], 4), vec![9, 10, 11], "伸びた継続");
        assert_eq!(d.draft(&[9, 10], 4), vec![11]);
        // さらに伸ばしても同じ (何度 feed しても短い候補は戻らない)。
        d.feed(&[7, 8, 9, 10, 11, 12]);
        assert_eq!(d.draft(&[7, 8], 4), vec![9, 10, 11, 12]);
    }

    /// task 1637: 16K 履歴でも引き当ては末尾 `max_suffix` 個だけを見る。
    /// 結果が周期どおりであることと、`draft_after` が同じであることを見る。
    #[test]
    fn sixteen_k_history_lookup_is_bounded() {
        const PERIOD: u32 = 37;
        let val = |i: u32| i % PERIOD + 100;
        let mut d = idx(3, 100_000, 8, 4);
        let toks: Vec<u32> = (0..16_384).map(val).collect();
        d.feed(&toks);
        assert_eq!(d.fed(), 16_384);
        let last = toks.len() as u32 - 1;
        // 末尾 3 トークンの継続は 1 周期前の同じ位置から引ける。
        let want: Vec<u32> = (1..=4).map(|j| val(last + j)).collect();
        assert_eq!(d.draft(&toks, 4), want);
        // 履歴全体を渡さなくても同じ (16K のコピーを作らない経路)。
        let mut key = toks.clone();
        key.push(want[0]);
        assert_eq!(d.draft_after(&toks, want[0], 4), d.draft(&key, 4));
        // 先頭を切り落とした履歴でも同じ (見るのは末尾だけ)。q0 = 次トークン
        // なので、引けるのはさらにその次から。
        let tail = &toks[toks.len() - 8..];
        let want2: Vec<u32> = (2..=5).map(|j| val(last + j)).collect();
        assert_eq!(d.draft_after(tail, want[0], 4), want2, "末尾 8 個で足りる");
    }

    /// task 1637: min_p の境界は「p < min_p で落とす」(p == min_p は通す)。
    #[test]
    fn min_p_boundary_is_inclusive() {
        let mut d = idx(3, 100, 8, 4);
        d.feed(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]);
        let ctx: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3];
        // 一様分布 (8 要素) なら draft[0] = 1 の確率はちょうど 1/8 (f32 で正確)。
        let logits = [0.0f32; 8];
        let p = 1.0f32 / 8.0;
        assert_eq!(
            offer_draft(&d, &ctx, 4, 4, &logits, p),
            vec![1, 2, 3],
            "p == min_p は通す"
        );
        assert!(
            offer_draft(&d, &ctx, 4, 4, &logits, p + 1e-6).is_empty(),
            "p < min_p は落とす"
        );
        // p = 1.0 の候補は min_p = 1.0 でも通す。
        let peaked = [0.0f32, 100.0];
        assert_eq!(
            offer_draft(&d, &ctx, 4, 4, &peaked, 1.0),
            vec![1, 2, 3],
            "p = 1.0 は min_p = 1.0 を通す"
        );
    }

    /// task 1637: 空 / 短い列 / 語彙外 / NaN でも panic しない (フィルタは
    /// 掛からないだけで draft はそのまま返る)。
    #[test]
    fn degenerate_inputs_never_panic() {
        let mut d = idx(3, 100, 8, 4);
        assert!(d.draft(&[], 4).is_empty(), "空の履歴");
        assert!(d.draft_after(&[], 0, 4).is_empty(), "空の履歴 (q0 のみ)");
        d.feed(&[]);
        d.feed(&[1]);
        assert!(d.draft(&[1], 4).is_empty(), "継続の無い 1 トークン");
        assert!(d.draft_after(&[], 1, 4).is_empty());
        d.feed(&[1, 2]);
        assert_eq!(d.draft(&[1], 4), vec![2]);
        // k = 0 は常に空。
        assert!(d.draft(&[1], 0).is_empty());
        assert!(d.draft_after(&[1], 2, 0).is_empty());
        // draft[0] が語彙の外 → フィルタを飛ばして draft を返す (panic しない)。
        // 辞書は [1] → [2] なので、q0 = 1 で draft は [2]。
        let ctx: Vec<u32> = Vec::new();
        assert_eq!(offer_draft(&d, &ctx, 1, 4, &[0.0f32], 0.9), vec![2]);
        // NaN の logits → 比較が false になり draft はそのまま返る。
        let nan = [f32::NAN; 3];
        assert_eq!(offer_draft(&d, &ctx, 1, 4, &nan, 0.9), vec![2]);
        // 空の logits でも panic しない。
        assert_eq!(offer_draft(&d, &ctx, 1, 4, &[], 0.9), vec![2]);
    }

    /// task 1637: 反復列を大量に feed してもエントリ数は上限内で、draft は
    /// 周期どおり (切れた短い候補が最新として残らない)。
    #[test]
    fn long_repetitive_stream_stays_within_bounds() {
        let mut d = idx(3, 50, 8, 4);
        let toks: Vec<u32> = std::iter::repeat([1u32, 2, 3])
            .take(10_000)
            .flatten()
            .collect();
        d.feed(&toks);
        assert!(d.len() <= 50, "エントリ上限を超えた: {}", d.len());
        // 最新の候補はストリーム末尾の位置 (継続が 3 本で切れている) なので
        // 3 本。draft は max_draft を超えない。
        assert_eq!(d.draft(&toks, 4), vec![1, 2, 3]);
        // 2 回目の feed でも変わらない (差分経路)。
        d.feed(&toks);
        assert!(d.len() <= 50);
        assert_eq!(d.draft(&toks, 4), vec![1, 2, 3]);
        // 末尾を 1 つ伸ばしても上限内で draft の長さは max_draft 以下
        // (末尾位置の候補は常に切れている = 最新が短い。伸長は
        // `incremental_feed_extends_tail_continuation` が見る)。
        let mut longer = toks.clone();
        longer.push(1);
        d.feed(&longer);
        assert!(d.len() <= 50);
        assert!(d.draft(&longer, 4).len() <= 4);
    }

    /// task 1637: エントリ上限 0 は「何も引けない辞書」(panic しない)。
    #[test]
    fn zero_entry_capacity_stores_nothing() {
        let mut d = idx(3, 0, 8, 4);
        d.feed(&[1, 2, 3, 4, 5]);
        assert_eq!(d.len(), 0);
        assert!(d.draft(&[1, 2, 3], 4).is_empty());
        assert!(d.draft_after(&[1, 2, 3], 4, 4).is_empty());
    }

    /// task 112: `offer_draft` は「`q0` を含む末尾」で辞書を引くので、
    /// `draft[0]` は `q0` の**次**の位置に揃う。`q0` を含めない旧 serve 配線
    /// (`NgramIndex::draft` に確定列をそのまま渡す) だと、継続の先頭
    /// (＝ `q0` スロットのトークン) が `draft[0]` になり、`spec_verify` の
    /// 最初の照合がパターン一致のときほど必ず壊れる (accept=0 の再現)。
    #[test]
    fn offer_draft_aligns_draft_after_q0() {
        let mut d = idx(3, 100, 8, 4);
        d.feed(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]);
        // 末尾が [...,1,2,3] で q0 = 4 (履歴では [1,2,3] の継続は [4,1,2,3])。
        let ctx: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3];
        let logits = [0.0f32; 8];
        let new = offer_draft(&d, &ctx, 4, 4, &logits, 0.0);
        assert_eq!(
            new,
            vec![1, 2, 3],
            "draft[0] は q0 の次 (1) に揃う: {new:?}"
        );
        // 旧配線 (q0 を含めない) は継続の先頭 4 = q0 そのものを draft[0] にする。
        let old = d.draft(&ctx, 4);
        assert_eq!(
            old,
            vec![4, 1, 2, 3],
            "旧配線は q0 スロットから始まる: {old:?}"
        );
        assert_eq!(old[0], 4, "旧配線の draft[0] は q0 と同じスロット");
    }

    /// task 112: `min_p` は候補の先頭トークンの softmax 確率で offer を落とす。
    /// 0 は無効 (確率が低くてもそのまま出す)。フィルタは候補の生成だけに効く。
    #[test]
    fn offer_draft_min_p_filters_low_probability_candidates() {
        let mut d = idx(3, 100, 8, 4);
        d.feed(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]);
        let ctx: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3];
        // トークン 1 (draft[0]) の確率を下げる: p(1) = e^-5 / (7 + e^-5) ≈ 9.6e-4。
        let mut logits = vec![0.0f32; 8];
        logits[1] = -5.0;
        // 無効 (0) はそのまま出す。
        assert_eq!(
            offer_draft(&d, &ctx, 4, 4, &logits, 0.0),
            vec![1, 2, 3],
            "min_p=0 はフィルタしない"
        );
        // 閾値未満は出さない (空 = 通常 decode にフォールバック)。
        assert!(
            offer_draft(&d, &ctx, 4, 4, &logits, 0.5).is_empty(),
            "低確率の候補は出さない"
        );
        // 閾値以上は出す。
        assert_eq!(
            offer_draft(&d, &ctx, 4, 4, &logits, 0.0009),
            vec![1, 2, 3],
            "確率が閾値以上の候補は出す"
        );
    }
}
