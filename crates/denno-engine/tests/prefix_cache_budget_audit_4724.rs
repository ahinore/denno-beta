//! task 4724: prefix cache の**メモリ予算境界**と**マルチセッション分離**の監査
//! (CPU のみ・決定的)。
//!
//! 対象は `denno_engine::prefix_cache::PrefixCache` (フラットなエントリ列 + LRU。
//! radix 木の「中間ノード / 兄弟分岐」は共有接頭辞を持つエントリ群に読み替える)
//! と `denno_engine::kv_cache` の snapshot/restore。task 4584 (敵対的プロンプト木)
//! とは狙いを分け、ここでは次を固定する:
//!
//! 1. **予算境界**: 予算 `0`、単体スナップショットより小さい予算、ちょうど
//!    一致 (exact-fit)、予算の引き上げ/引き下げ。どの操作後も
//!    `total_weight() <= max_tokens()` で、合計は各エントリ重みの飽和和に一致する。
//! 2. **同一キーの再挿入**: 重複計上も evicted エントリの取り残しも起きない
//!    (常に 1 エントリ・合計は最新の重み)。
//! 3. **混在操作の決定性**: insert / lookup / touch / evict(resize) を固定 seed で
//!    混在させ、同一操作列が常に同一の store 状態 (エントリ列・重み・KV) を生む。
//! 4. **マルチセッション分離**: セッション A のエントリ復元・スロット内容の変更が
//!    セッション B から見えるキャッシュ状態 (store のエントリ / 他スロットの KV) を
//!    変えない。復元はコピーであり、store は `&self` のまま不変。
//! 5. **敵対的キー**: 空トークン列 `[]`・単一 `[0]`・長い共有接頭辞 + 末尾 1 トークン
//!    だけの分岐・`u32::MAX`。
//! 6. **会計の整数境界**: `kv_len = usize::MAX` でも飽和してラップせず、予算判定・
//!    eviction が機能する (debug ビルドでは素の加算が panic になるため、
//!    release と debug の両方で同じ結果になることをこのファイル自体で担保する)。
//!
//! 乱数・時刻・環境変数・GPU に依存しない。KV 次元は合成した最小形状のみ。

use denno_engine::engine::Engine;
use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::{GdnStateSnapshot, PrefixCache};
use denno_engine::testutil::kv_sensitive_engine;
use denno_engine::{ChatOutput, GenParams};

/// 1 層 × kv_dim 2 の KvCache の bytes_per_token = 1*2*2*4。
const BPT: usize = 16;

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

/// 1 層 × kv_dim 2 のキャッシュを作り、先頭 `len` 行に `base` 由来の決定的な値を
/// 書き込んで len を進める。同じ (len, base) は常に同じ内容になる。
fn filled_cache(len: usize, base: f32) -> KvCache {
    let mut c = KvCache::new(1, 2, len.max(64));
    {
        let (k, v) = c.kv_bufs(0, len);
        for i in 0..len * 2 {
            k[i] = base + i as f32;
            v[i] = -(base + i as f32);
        }
    }
    c.advance(len);
    c
}

/// 1 層 × kv_dim 2 用の PrefixCache (bytes_per_token = 16)。
fn pc(max_tokens: usize) -> PrefixCache {
    PrefixCache::new(max_tokens, BPT)
}

/// 2 層 (層 1 が GDN スロット) のキャッシュ。KV は層 0 のみ。
/// bytes_per_token は KV 層 1 本ぶん = 16 (層 1 は KV 非保持)。
fn gdn_cache(len: usize, base: f32, ssm_val: f32) -> KvCache {
    let mut c = KvCache::new(2, 2, 64);
    c.attach_gdn_slot(1, 2, 4);
    {
        let (k, v) = c.kv_bufs(0, len);
        for i in 0..len * 2 {
            k[i] = base + i as f32;
            v[i] = -(base + i as f32);
        }
        let (cv, ssm) = c.gdn_state_mut(1).expect("gdn slot");
        cv.copy_from_slice(&[ssm_val, ssm_val + 1.0]);
        ssm.copy_from_slice(&[ssm_val, 0.0, -ssm_val, 1.0]);
    }
    c.advance(len);
    c
}

/// store の公開フィールドだけから重み合計を独立に再計算する参照実装。
/// 実装側と同じ飽和加算 (P4484/P4264) を写すが、コード経路は別。
fn ref_weight(store: &PrefixCache, bpt: usize) -> usize {
    store.entries().iter().fold(0usize, |acc, e| {
        let gdn_bytes = e.gdn.as_ref().map_or(0usize, |states| {
            states.iter().flatten().fold(0usize, |a, (c, s)| {
                a.saturating_add(c.len().saturating_add(s.len()).saturating_mul(4))
            })
        });
        let gdn_tokens = gdn_bytes.saturating_add(bpt - 1) / bpt;
        acc.saturating_add(e.kv_len.saturating_add(gdn_tokens))
    })
}

/// 会計の不変条件 (合計 == 参照値・予算内・重複 prompt なし・空エントリなし)。
fn assert_accounting(store: &PrefixCache, bpt: usize) {
    let total = store.total_weight();
    assert_eq!(total, ref_weight(store, bpt), "合計が参照値と不一致");
    assert!(
        total <= store.max_tokens(),
        "予算超過: {total} > {}",
        store.max_tokens()
    );
    for (i, e) in store.entries().iter().enumerate() {
        assert!(!e.prompt.is_empty(), "空 prompt のエントリ {i}");
        assert!(e.kv_len > 0, "kv_len 0 のエントリ {i}");
        for (j, o) in store.entries().iter().enumerate().skip(i + 1) {
            assert_ne!(e.prompt, o.prompt, "重複 prompt ({i}, {j})");
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 予算 0 / 予算 < 単体スナップショット / exact-fit
// ---------------------------------------------------------------------------

/// 予算 0 は何も受理しない。予算を戻しても拒否済みエントリは復活しない
/// (fail-closed で panic もしない)。GDN 状態付きでも同じ。
#[test]
fn zero_budget_accepts_nothing() {
    let mut store = pc(0);
    store.insert(vec![1], &filled_cache(1, 1.0), 1);
    store.insert(vec![1, 2, 3, 4], &filled_cache(4, 1.0), 4);
    store.insert_snapshot(vec![9], vec![vec![1.0; 2]], vec![vec![1.0; 2]], 1, None);
    let c = gdn_cache(4, 1.0, 2.0);
    store.insert_snapshot(
        vec![5, 6, 7, 8],
        c.snapshot(4).0,
        c.snapshot(4).1,
        4,
        Some(c.gdn_snapshot()),
    );
    assert!(store.is_empty(), "予算 0 でエントリが入った");
    assert_eq!(store.total_weight(), 0);
    assert!(store.best_match(&[1]).is_none());
    assert!(!store.contains_prompt(&[1]));

    // 予算を戻しても、拒否された挿入は残っていない
    store.set_max_tokens(100);
    assert!(store.is_empty(), "拒否済みエントリが復活した");
    store.insert(vec![1], &filled_cache(1, 1.0), 1);
    assert_eq!(store.len(), 1);
    assert_accounting(&store, BPT);
}

/// 単体で予算を超えるスナップショットは拒否され、既存エントリは一切変わらない。
#[test]
fn budget_below_single_snapshot_is_rejected_without_side_effects() {
    let mut store = pc(3);
    // 予算ちょうど (3) は入る
    store.insert(vec![1], &filled_cache(3, 1.0), 3);
    assert_eq!(store.len(), 1);
    let before_total = store.total_weight();
    let before_k = store.entries()[0].k.clone();

    // 重み 4 > 予算 3 → 拒否
    store.insert(vec![2], &filled_cache(4, 2.0), 4);
    assert_eq!(store.len(), 1, "予算超過エントリが入った");
    assert_eq!(store.total_weight(), before_total);
    assert_eq!(store.entries()[0].k, before_k, "既存エントリが変わった");
    assert!(!store.contains_prompt(&[2]));

    // GDN 状態込みの重み 3 + 2 = 5 > 3 → 拒否
    let c = gdn_cache(3, 3.0, 1.0);
    store.insert_snapshot(
        vec![3],
        c.snapshot(3).0,
        c.snapshot(3).1,
        3,
        Some(c.gdn_snapshot()),
    );
    assert_eq!(store.len(), 1, "状態込み予算超過エントリが入った");
    assert_accounting(&store, BPT);
}

/// 予算ちょうど (exact-fit) は受理され、合計は上限に張り付く。
/// さらに 1 トークンでも大きいエントリは受理されない。
#[test]
fn exact_fit_budget_is_accepted() {
    let mut store = pc(4);
    store.insert(vec![1, 2, 3, 4], &filled_cache(4, 1.0), 4);
    assert_eq!(store.len(), 1);
    assert_eq!(store.total_weight(), 4, "exact-fit が受理されていない");
    assert_accounting(&store, BPT);

    // 上限ちょうどで 2 本目 (合計 8) → LRU eviction で 1 本に戻る
    store.insert(vec![5, 6, 7, 8], &filled_cache(4, 2.0), 4);
    assert_eq!(store.len(), 1, "exact-fit 2 本目で eviction が効いていない");
    assert_eq!(store.total_weight(), 4);
    assert!(store.contains_prompt(&[5, 6, 7, 8]), "新しい方が残る");
    assert_accounting(&store, BPT);

    // 予算 4 に対して重み 5 は拒否
    store.insert(vec![9], &filled_cache(5, 3.0), 5);
    assert_eq!(store.len(), 1);
    assert_accounting(&store, BPT);
}

/// GDN 状態のトークン換算は切り上げ。境界 (ちょうど割り切れる / 1 バイト余る) を
/// exact-fit 予算で確認する。
#[test]
fn exact_fit_with_gdn_ceiling_division() {
    // conv 2 + ssm 4 = 6 f32 = 24B → ceil(24/16) = 2 トークン
    let c = gdn_cache(4, 1.0, 5.0);
    let gdn = c.gdn_snapshot();
    let gdn_bytes: usize = gdn
        .iter()
        .flatten()
        .map(|(cv, ssm)| (cv.len() + ssm.len()) * 4)
        .sum();
    assert_eq!(gdn_bytes, 24);
    let gdn_tokens = gdn_bytes.div_ceil(BPT);
    assert_eq!(gdn_tokens, 2);

    // 重み = 4 + 2 = 6 が exact-fit
    let mut store = pc(4 + gdn_tokens);
    store.insert_snapshot(
        vec![1, 2, 3, 4],
        c.snapshot(4).0,
        c.snapshot(4).1,
        4,
        Some(gdn),
    );
    assert_eq!(store.len(), 1, "exact-fit (GDN 込み) が拒否された");
    assert_eq!(store.total_weight(), 4 + gdn_tokens);
    assert_accounting(&store, BPT);

    // 1 トークン小さい予算では拒否
    let c2 = gdn_cache(4, 2.0, 6.0);
    let mut store2 = pc(4 + gdn_tokens - 1);
    store2.insert_snapshot(
        vec![1, 2, 3, 4],
        c2.snapshot(4).0,
        c2.snapshot(4).1,
        4,
        Some(c2.gdn_snapshot()),
    );
    assert!(store2.is_empty(), "予算より重い GDN エントリが入った");
}

// ---------------------------------------------------------------------------
// 2. 同一 prompt キーの再挿入
// ---------------------------------------------------------------------------

/// 同一 prompt の再挿入は in-place 置換。重複計上も evicted エントリの
/// 取り残しも起きない (常に 1 エントリ・合計は最新の重み)。
#[test]
fn repeated_identical_keys_do_not_double_count() {
    let mut store = pc(100);
    for i in 1..=50usize {
        let len = 1 + (i % 7);
        store.insert(vec![7, 8, 9], &filled_cache(len, i as f32), len);
        assert_eq!(store.len(), 1, "同一キーが {i} 回目で重複した");
        assert_eq!(store.total_weight(), len, "重みが重複計上された");
        assert_eq!(store.entries()[0].kv_len, len);
        assert_accounting(&store, BPT);
    }
}

/// 予算超過になる同一キーの再挿入は拒否され、古いエントリがそのまま残る
/// (計上も変わらない = 取り残しなし)。
#[test]
fn repeated_identical_key_over_budget_keeps_old_entry() {
    let mut store = pc(4);
    store.insert(vec![1, 2], &filled_cache(4, 1.0), 4);
    let before_k = store.entries()[0].k.clone();
    for _ in 0..10 {
        store.insert(vec![1, 2], &filled_cache(5, 2.0), 5); // 重み 5 > 4
        assert_eq!(store.len(), 1);
        assert_eq!(store.total_weight(), 4);
        assert_eq!(store.entries()[0].kv_len, 4);
        assert_eq!(store.entries()[0].k, before_k, "拒否時に既存が壊れた");
    }
    assert_accounting(&store, BPT);
}

/// 予算の引き下げは LRU 順に eviction し、引き上げても evict 済みは復活しない。
#[test]
fn budget_shrink_and_regrow_are_lru_deterministic() {
    let mut store = pc(12);
    store.insert(vec![1], &filled_cache(4, 1.0), 4);
    store.insert(vec![2], &filled_cache(4, 2.0), 4);
    store.insert(vec![3], &filled_cache(4, 3.0), 4);
    assert_eq!(store.len(), 3);

    store.touch(0); // [1] を最近使用に (eviction 順: 2 → 3 → 1)
    store.set_max_tokens(4);
    assert_eq!(store.len(), 1, "LRU eviction が 1 本まで減らしていない");
    assert!(store.contains_prompt(&[1]), "touch した最新が残っていない");
    assert_accounting(&store, BPT);

    store.set_max_tokens(12);
    assert_eq!(store.len(), 1, "evict 済みエントリが復活した");
    assert_accounting(&store, BPT);

    // 0 まで落とすと空、戻しても空
    store.set_max_tokens(0);
    assert!(store.is_empty());
    store.set_max_tokens(12);
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);
}

// ---------------------------------------------------------------------------
// 3. 混在操作 (insert / lookup / touch / evict) の決定性
// ---------------------------------------------------------------------------

/// 決定的な xorshift64* (テストの再現性のためだけに使う)。
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// 同一の混在操作列を 2 つの store に流すと、途中のどの時点でも
/// (エントリ列・重み・lookup 結果・eviction 後の残存集合が) 完全一致する。
/// 時刻・乱数・ハッシュ順に依存しないことを固定する。
#[test]
fn interleaved_insert_lookup_evict_is_deterministic() {
    // 予算は単体スナップショットより小さくならない範囲で動かす
    let budgets = [1usize, 2, 3, 4, 6, 8, 12, 16, 32];
    let prompts: Vec<Vec<u32>> = vec![
        vec![1],
        vec![1, 2],
        vec![1, 2, 3],
        vec![1, 2, 9],
        vec![7],
        vec![0],
        vec![u32::MAX],
        vec![7, 7, 7, 7],
    ];

    let run_seq = |seed: u64| -> Vec<(usize, usize, Vec<Vec<u32>>, Vec<Vec<Vec<f32>>>)> {
        let mut rng = Rng::new(seed);
        let mut store = pc(8);
        let mut trace = Vec::new();
        for step in 0..400usize {
            match rng.below(5) {
                0 | 1 => {
                    let p = prompts[rng.below(prompts.len())].clone();
                    let len = 1 + rng.below(6);
                    store.insert(p, &filled_cache(len, step as f32), len);
                }
                2 => {
                    let p = prompts[rng.below(prompts.len())].clone();
                    let _ = store.best_match(&p);
                    let _ = store.best_full_match(&p);
                }
                3 => {
                    if !store.is_empty() {
                        let i = rng.below(store.len());
                        store.touch(i);
                    }
                }
                _ => {
                    store.set_max_tokens(budgets[rng.below(budgets.len())]);
                }
            }
            assert_accounting(&store, BPT);
            trace.push((
                store.len(),
                store.total_weight(),
                store.entries().iter().map(|e| e.prompt.clone()).collect(),
                store.entries().iter().map(|e| e.k.clone()).collect(),
            ));
        }
        trace
    };

    let a = run_seq(0x4724_0001);
    let b = run_seq(0x4724_0001);
    assert_eq!(a, b, "同一操作列で store の状態が分岐した");
}

// ---------------------------------------------------------------------------
// 4. 敵対的キー
// ---------------------------------------------------------------------------

/// 空トークン列 `[]` は挿入・照合の両方で安全に無視される。
#[test]
fn adversarial_empty_token_slice() {
    let mut store = pc(100);
    store.insert(vec![], &filled_cache(2, 1.0), 2);
    store.insert_snapshot(vec![], vec![vec![0.0; 4]], vec![vec![0.0; 4]], 2, None);
    assert!(store.is_empty(), "空 prompt が格納された");
    assert!(store.best_match(&[]).is_none());
    assert!(store.best_full_match(&[]).is_none());
    assert!(!store.contains_prompt(&[]));
    assert!(!store.restore_into(0, 1, &mut KvCache::new(1, 2, 64)));
    assert_accounting(&store, BPT);
}

/// 単一トークン `[0]` と `u32::MAX` は通常のキーとして扱われる
/// (0 を「未使用」等の番兵にしていない)。
#[test]
fn adversarial_zero_and_u32_max_tokens() {
    let mut store = pc(100);
    store.insert(vec![0], &filled_cache(1, 1.0), 1);
    store.insert(vec![u32::MAX], &filled_cache(1, 2.0), 1);
    assert_eq!(store.len(), 2);
    assert_eq!(store.best_match(&[0, 0, 0]), Some((0, 1)));
    assert_eq!(store.best_full_match(&[0, 1, 2]), Some((0, 1)));
    assert_eq!(store.best_match(&[u32::MAX]), Some((1, 1)));
    assert_eq!(store.best_full_match(&[u32::MAX]), Some((1, 1)));
    // 0 と u32::MAX は別キー (ハッシュ衝突等で同一視されない)
    assert_eq!(store.best_match(&[u32::MAX, 0]), Some((1, 1)));
    assert_accounting(&store, BPT);
}

/// 長い共有接頭辞 + 末尾 1 トークンだけの分岐。
/// LCP は接頭辞長で頭打ち、完全一致は成立せず、復元行は混ざらない。
#[test]
fn adversarial_long_shared_prefix_single_token_divergence() {
    const N: usize = 512;
    let mut store = pc(4 * N);
    let mut prefix = vec![7u32; N];
    prefix[N - 1] = 7;

    let mut a = prefix.clone();
    a.push(1);
    let mut b = prefix.clone();
    b.push(2);
    store.insert(a.clone(), &filled_cache(a.len(), 1.0), a.len());
    store.insert(b.clone(), &filled_cache(b.len(), 2.0), b.len());
    assert_eq!(store.len(), 2);
    assert_accounting(&store, BPT);

    // 末尾だけ違うクエリ: LCP は N (同点は先のエントリ)、完全一致は無し
    let mut q = prefix.clone();
    q.push(3);
    assert_eq!(store.best_match(&q), Some((0, N)));
    assert!(store.best_full_match(&q).is_none());

    // 接頭辞ぶんの復元はエントリ A の行とビット一致し、B の行は混ざらない
    let mut dst = KvCache::new(1, 2, 1024);
    assert!(store.restore_into(0, N, &mut dst));
    assert_eq!(dst.len(), N);
    let (k, v) = dst.kv_bufs_ref(0);
    let a_k = &store.entries()[0].k[0];
    let a_v = &store.entries()[0].v[0];
    assert_eq!(k[..N * 2], a_k[..N * 2]);
    assert_eq!(v[..N * 2], a_v[..N * 2]);

    // B を全長復元すると B の内容 (末尾 1 トークンまで)
    let mut dst2 = KvCache::new(1, 2, 1024);
    assert!(store.restore_into(1, b.len(), &mut dst2));
    assert_eq!(dst2.len(), b.len());
    let (k2, _) = dst2.kv_bufs_ref(0);
    assert_eq!(k2[..b.len() * 2], store.entries()[1].k[0][..b.len() * 2]);
}

// ---------------------------------------------------------------------------
// 5. 会計の整数境界 (debug / release 共通)
// ---------------------------------------------------------------------------

/// `kv_len = usize::MAX` でも重みは飽和してラップしない。
/// - `usize::MAX` 予算では受理され、合計は `usize::MAX` に飽和する
/// - `usize::MAX - 1` 予算では拒否される (ラップで小さく見えない)
/// - 予算を 1 下げると必ずそのエントリが evict され、予算内に戻る
#[test]
fn usize_max_kv_len_saturates_without_overflow() {
    // usize::MAX 予算: 受理される
    let mut store = pc(usize::MAX);
    store.insert_snapshot(vec![1], vec![vec![]], vec![vec![]], usize::MAX, None);
    assert_eq!(store.len(), 1, "飽和重みが受理されていない");
    assert_eq!(store.total_weight(), usize::MAX, "重みが飽和していない");
    assert_accounting(&store, BPT);

    // 2 本目 (重み 4) を足しても合計は飽和したまま・eviction は走らない
    store.insert(vec![2], &filled_cache(4, 1.0), 4);
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), usize::MAX);
    assert_accounting(&store, BPT);

    // 予算を 1 下げると飽和エントリが LRU で必ず退避される
    store.set_max_tokens(usize::MAX - 1);
    assert_eq!(store.len(), 1, "飽和エントリが退避されていない");
    assert!(store.contains_prompt(&[2]));
    assert_accounting(&store, BPT);

    // usize::MAX - 1 予算では最初から拒否
    let mut store2 = pc(usize::MAX - 1);
    store2.insert_snapshot(vec![1], vec![vec![]], vec![vec![]], usize::MAX, None);
    assert!(store2.is_empty(), "飽和重みがラップして受理された");
    assert_eq!(store2.total_weight(), 0);
}

/// bytes_per_token が極端でも重み計算がアンダーフロー/オーバーフローしない
/// (実装は `bytes_per_token.max(1)` で 0 除算を避け、切り上げの `- 1` も安全)。
#[test]
fn extreme_bytes_per_token_is_safe() {
    for bpt in [0usize, 1, 2, 3, 15, 16, 17, usize::MAX] {
        let mut store = PrefixCache::new(1_000_000, bpt);
        let c = gdn_cache(4, 1.0, 2.0);
        store.insert_snapshot(
            vec![1, 2, 3, 4],
            c.snapshot(4).0,
            c.snapshot(4).1,
            4,
            Some(c.gdn_snapshot()),
        );
        let effective = bpt.max(1);
        assert_eq!(store.total_weight(), ref_weight(&store, effective));
        assert!(store.total_weight() >= 4, "KV ぶんの重みが消えた");
        assert_accounting(&store, effective);
    }
}

// ---------------------------------------------------------------------------
// 6. マルチセッション分離 (store レベル)
// ---------------------------------------------------------------------------

/// セッション A のエントリを復元してスロットを書き換えても、
/// store のエントリ (セッション B から見えるキャッシュ状態) は不変。
/// 復元はコピーであり、別スロットの KV と共有されない。
#[test]
fn restore_copies_and_never_mutates_store_or_other_slots() {
    let mut store = pc(100);
    store.insert(vec![1, 2, 3, 4], &filled_cache(4, 1.0), 4); // A
    store.insert(vec![1, 2, 9, 9], &filled_cache(4, 2.0), 4); // B (先頭 2 トークン共有)

    let a_k = store.entries()[0].k.clone();
    let a_v = store.entries()[0].v.clone();
    let b_k = store.entries()[1].k.clone();
    let b_v = store.entries()[1].v.clone();

    // A をセッション A のスロットへ復元し、decode を模して行を破壊
    let mut slot_a = KvCache::new(1, 2, 64);
    assert!(store.restore_into(0, 4, &mut slot_a));
    {
        let (k, v) = slot_a.kv_bufs(0, 4);
        k.fill(-999.0);
        v.fill(-999.0);
    }

    // その後に B を別スロットへ復元: B の内容は元のまま
    let mut slot_b = KvCache::new(1, 2, 64);
    assert!(store.restore_into(1, 4, &mut slot_b));
    let (bk, bv) = slot_b.kv_bufs_ref(0);
    assert_eq!(bk[..8], b_k[0][..8], "B の KV が A の変更の影響を受けた");
    assert_eq!(bv[..8], b_v[0][..8]);

    // store 自体も不変 (A のエントリから再復元しても元の内容)
    assert_eq!(store.entries()[0].k, a_k);
    assert_eq!(store.entries()[0].v, a_v);
    assert_eq!(store.entries()[1].k, b_k);
    assert_eq!(store.entries()[1].v, b_v);
    let mut slot_a2 = KvCache::new(1, 2, 64);
    assert!(store.restore_into(0, 4, &mut slot_a2));
    let (ak, _) = slot_a2.kv_bufs_ref(0);
    assert_eq!(ak[..8], a_k[0][..8], "A のスナップショットが壊れた");
    assert_accounting(&store, BPT);
}

/// GDN 状態も同様にコピーで分離される。A の状態を復元して書き換えても
/// store と B の状態は変わらない。
#[test]
fn gdn_restore_is_isolated_between_sessions() {
    let ca = gdn_cache(4, 1.0, 3.0);
    let cb = gdn_cache(4, 2.0, -7.0);
    let mut store = pc(100);
    store.insert_snapshot(
        vec![1, 2, 3, 4],
        ca.snapshot(4).0,
        ca.snapshot(4).1,
        4,
        Some(ca.gdn_snapshot()),
    );
    store.insert_snapshot(
        vec![1, 2, 5, 6],
        cb.snapshot(4).0,
        cb.snapshot(4).1,
        4,
        Some(cb.gdn_snapshot()),
    );
    let a_gdn: GdnStateSnapshot = store.entries()[0].gdn.clone().unwrap();
    let b_gdn: GdnStateSnapshot = store.entries()[1].gdn.clone().unwrap();

    // A を復元して状態を破壊
    let mut slot_a = KvCache::new(2, 2, 64);
    slot_a.attach_gdn_slot(1, 2, 4);
    assert!(store.restore_into(0, 4, &mut slot_a));
    {
        let (cv, ssm) = slot_a.gdn_state_mut(1).unwrap();
        cv.fill(123.0);
        ssm.fill(456.0);
    }

    // B を復元: B の状態は元のまま
    let mut slot_b = KvCache::new(2, 2, 64);
    slot_b.attach_gdn_slot(1, 2, 4);
    assert!(store.restore_into(1, 4, &mut slot_b));
    let (bcv, bssm) = slot_b.gdn_state_ref(1).unwrap();
    assert_eq!(bcv, b_gdn[1].as_ref().unwrap().0.as_slice());
    assert_eq!(bssm, b_gdn[1].as_ref().unwrap().1.as_slice());

    // store のエントリ状態も不変
    assert_eq!(store.entries()[0].gdn.as_ref(), Some(&a_gdn));
    assert_eq!(store.entries()[1].gdn.as_ref(), Some(&b_gdn));
    assert_accounting(&store, BPT);
}

// ---------------------------------------------------------------------------
// 7. マルチセッション分離 (engine レベル・KV 依存モデルで出力一致)
// ---------------------------------------------------------------------------

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn run(e: &mut Engine, prompt: &str, max_tokens: usize) -> ChatOutput {
    let mut s = e
        .begin_completion(prompt, &params(max_tokens))
        .expect("begin_completion");
    e.install_session(&mut s).expect("install_session");
    assert!(
        !e.step_chat(&mut s, &mut |_| {}).expect("prefill step"),
        "prefill で完了した (max_tokens の前提が崩れた)"
    );
    while !e.step_chat(&mut s, &mut |_| {}).expect("decode step") {}
    e.release_session(&mut s);
    s.into_output()
}

/// セッション A → B → A → B と交互に実行しても、各出力はフレッシュ実行と
/// 完全一致する。A の復元 (KV 行の書き込み) が B のエントリを壊さず、
/// B の復元が A のエントリを壊さないことを KV 依存モデルの出力で固定する。
#[test]
fn engine_sessions_do_not_see_each_others_restores() {
    // t0..t15 の生トークン列 (chat template を通さない)
    let a = "t0 t1 t2 t3 t4";
    let b = "t0 t5 t6 t7 t8";

    let mut ref_a = kv_sensitive_engine("iso4724-a", None).unwrap();
    let expect_a = run(&mut ref_a, a, 3);
    let mut ref_b = kv_sensitive_engine("iso4724-b", None).unwrap();
    let expect_b = run(&mut ref_b, b, 3);

    let mut e = kv_sensitive_engine("iso4724", None).unwrap();
    let a1 = run(&mut e, a, 3);
    let b1 = run(&mut e, b, 3);
    let a2 = run(&mut e, a, 3);
    let b2 = run(&mut e, b, 3);

    assert_eq!(a1, expect_a, "1 回目の A が参照と不一致");
    assert_eq!(b1, expect_b, "1 回目の B が参照と不一致");
    assert_eq!(a2, expect_a, "A の再実行が参照と不一致 (B に壊された)");
    assert_eq!(b2, expect_b, "B の再実行が参照と不一致 (A に壊された)");
    assert_eq!(
        e.prefix_cache_entries(),
        2,
        "2 セッション分のエントリが残っていない"
    );
}
