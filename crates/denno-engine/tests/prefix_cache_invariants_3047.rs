//! task 3047: denno-engine の prefix cache (挿入 / 最長接頭辞 / 退避 /
//! バイト計上) と、KV スナップショットのトークン指紋 (衝突検証) の監査。
//!
//! 対象は `denno_engine::prefix_cache::PrefixCache` と
//! `denno_engine::kv_snapshot`。GPU・外部モデル不要の合成データだけを使う。
//!
//! 監査で固定する不変条件:
//!
//! 1. 挿入境界: 空 prompt / kv_len 0 / 単体で予算超過のスナップショットは
//!    拒否され、**既存エントリを巻き込んで退避しない** (拒否は無変更)。
//! 2. 同一 prompt の再挿入は「その場で置き換え」(index 不変・重複しない) で、
//!    LRU 時刻だけが更新される。置き換え後の重みで予算を超えれば、
//!    置き換えたエントリ以外が LRU 順に落ちる。
//! 3. 最長接頭辞: `best_match` / `best_full_match` は総当たりと完全一致し、
//!    LCP は必ず `min(entry.prompt.len(), query.len())` 以下。同点は走査順で
//!    先のエントリ (挿入順) に固定され、`touch` では並びが変わらない。
//! 4. トークン指紋 (`kv_snapshot::prompt_hash`) は長さを混ぜ、順序に敏感で、
//!    小さな全列挙コーパス内で衝突しない。`load` は指紋 **と** n_tokens の
//!    両方を照合するので、長さの違うプロンプトが同じ指紋でも受理されない。
//!    不一致時は復元先を一切変更しない。
//! 5. 退避: 合計重みが予算以下になるまで `last_used` の最小から 1 本ずつ
//!    落とす。残るのは「最近使われた順の suffix」で、予算 0 は全捨て。
//!    予算を上げても既存エントリは消えない。
//! 6. 参照共有なし: 復元は値をコピーする (`restore_into` は `&self`)。復元先の
//!    バッファを書き換えてもエントリ / 他の復元先は変わらず、エントリを
//!    全退避しても復元済みキャッシュは無傷 (refcount の代わりに所有権で保証)。
//! 7. バイト計上: 重み = kv_len + ceil(GDN 状態バイト / bytes_per_token)。
//!    KV 層の実バイト数は kv_len * bytes_per_token と一致し、全層 GDN の
//!    キャッシュ (bytes_per_token = 0) でも 1 バイトスケールにクランプされる。
//!    壊れた巨大 kv_len は飽和演算で必ず予算超過になり拒否される。
//! 8. `&PrefixCache` は複数スレッドから同時に参照でき (Send + Sync)、
//!    読み取り経路は内部可変状態を持たない。

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{self, SnapshotError};
use denno_engine::model::exp_stats::{FNV_OFFSET, FNV_PRIME};
use denno_engine::prefix_cache::{GdnStateSnapshot, PrefixCache};

const KV_DIM: usize = 2;
/// `KvCache::new(1, 2, _)` の K/V (1 層 × kv_dim 2 × f32 × K,V)。
const BPT_1L: usize = KV_DIM * 2 * std::mem::size_of::<f32>();

// ---------------------------------------------------------------------------
// 決定的な乱数と合成データ
// ---------------------------------------------------------------------------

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

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// プロンプトは `tag * 100 + i`。tag から KV の期待値を復元できる。
fn make_prompt(tag: u32, len: usize) -> Vec<u32> {
    (0..len).map(|i| tag * 100 + i as u32).collect()
}

/// 層 0 が KV のキャッシュへ決定的な行を書き、len = `len` にする。
fn fill_kv1(cache: &mut KvCache, tag: u32, len: usize) {
    assert!(!cache.has_gdn_slot(0), "層 0 は KV 層であること");
    let (k, v) = cache.kv_bufs(0, len);
    for i in 0..len {
        k[i * KV_DIM] = tag as f32 + 0.5;
        k[i * KV_DIM + 1] = i as f32;
        v[i * KV_DIM] = -(i as f32);
        v[i * KV_DIM + 1] = tag as f32;
    }
    cache.advance(len);
}

fn expected_row(tag: u32, i: usize) -> ([f32; KV_DIM], [f32; KV_DIM]) {
    ([tag as f32 + 0.5, i as f32], [-(i as f32), tag as f32])
}

/// 新しい 1 層キャッシュに `kv_len` 行を書き、スナップショットを返す。
fn snapshot1(tag: u32, kv_len: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut c = KvCache::new(1, KV_DIM, 128);
    fill_kv1(&mut c, tag, kv_len);
    c.snapshot(kv_len)
}

fn insert1(pc: &mut PrefixCache, tag: u32, prompt_len: usize, kv_len: usize) {
    let (k, v) = snapshot1(tag, kv_len);
    pc.insert_snapshot(make_prompt(tag, prompt_len), k, v, kv_len, None);
}

/// エントリ 1 本の重み (prefix_cache の式と同じ)。
fn weight_of(kv_len: usize, gdn: &Option<GdnStateSnapshot>, bpt: usize) -> usize {
    let gdn_bytes: usize = match gdn {
        None => 0,
        Some(states) => states
            .iter()
            .flatten()
            .map(|(c, s)| (c.len() + s.len()) * std::mem::size_of::<f32>())
            .sum(),
    };
    kv_len + (gdn_bytes + bpt - 1) / bpt
}

// ---------------------------------------------------------------------------
// 総当たりの期待値
// ---------------------------------------------------------------------------

fn brute_best_match(pc: &PrefixCache, query: &[u32]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (i, e) in pc.entries().iter().enumerate() {
        let lcp = e
            .prompt
            .iter()
            .zip(query.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if lcp == 0 {
            continue;
        }
        if best.map_or(true, |(_, bl)| lcp > bl) {
            best = Some((i, lcp));
        }
    }
    best
}

fn brute_best_full_match(pc: &PrefixCache, query: &[u32]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (i, e) in pc.entries().iter().enumerate() {
        if e.prompt.is_empty()
            || e.prompt.len() > query.len()
            || query[..e.prompt.len()] != e.prompt[..]
        {
            continue;
        }
        if best.map_or(true, |(_, bl)| e.prompt.len() > bl) {
            best = Some((i, e.prompt.len()));
        }
    }
    best
}

/// 任意の操作直後に成り立つべき不変条件。
fn check_invariants(pc: &PrefixCache, bpt: usize, ctx: &str) {
    assert!(
        pc.total_weight() <= pc.max_tokens(),
        "{ctx}: total_weight {} > max_tokens {}",
        pc.total_weight(),
        pc.max_tokens()
    );
    assert_eq!(pc.len(), pc.entries().len(), "{ctx}: len と entries");

    let mut sum = 0usize;
    for (i, e) in pc.entries().iter().enumerate() {
        assert!(!e.prompt.is_empty(), "{ctx}: 空 prompt のエントリ {i}");
        assert!(e.kv_len >= 1, "{ctx}: kv_len 0 のエントリ {i}");
        assert_eq!(e.k.len(), e.v.len(), "{ctx}: K/V の層数 {i}");
        let w = weight_of(e.kv_len, &e.gdn, bpt);
        assert_eq!(
            pc.entries()[i].kv_len,
            e.kv_len,
            "{ctx}: kv_len が読むたびに変わる"
        );
        sum += w;

        for layer in 0..e.k.len() {
            let gdn_layer = e.gdn.as_ref().map_or(false, |g| g[layer].is_some());
            if gdn_layer {
                assert!(
                    e.k[layer].is_empty() && e.v[layer].is_empty(),
                    "{ctx}: GDN 層 {layer} に KV がある"
                );
            } else {
                assert_eq!(
                    e.k[layer].len(),
                    e.kv_len * KV_DIM,
                    "{ctx}: K 行長 (層 {layer})"
                );
                assert_eq!(
                    e.v[layer].len(),
                    e.kv_len * KV_DIM,
                    "{ctx}: V 行長 (層 {layer})"
                );
            }
        }
        if let Some(g) = &e.gdn {
            assert_eq!(g.len(), e.k.len(), "{ctx}: GDN 状態の層数 {i}");
        }
    }
    assert_eq!(sum, pc.total_weight(), "{ctx}: 重み合計の再計算");

    // 同一 prompt を二重に持たない。
    for a in 0..pc.entries().len() {
        for b in (a + 1)..pc.entries().len() {
            assert_ne!(
                pc.entries()[a].prompt,
                pc.entries()[b].prompt,
                "{ctx}: 重複 prompt ({a}, {b})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 挿入境界
// ---------------------------------------------------------------------------

#[test]
fn insert_boundaries_reject_without_disturbing_existing_entries() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(10, bpt);
    insert1(&mut pc, 1, 4, 4);
    assert_eq!(pc.len(), 1);
    let before = pc.entries()[0].k[0].clone();

    // 空 prompt
    let (k, v) = snapshot1(2, 4);
    pc.insert_snapshot(Vec::new(), k, v, 4, None);
    assert_eq!(pc.len(), 1, "空 prompt が入った");

    // kv_len 0
    let (k, v) = snapshot1(2, 1);
    pc.insert_snapshot(make_prompt(2, 1), k, v, 0, None);
    assert_eq!(pc.len(), 1, "kv_len 0 が入った");

    // 単体で予算超過 (weight 11 > 10)
    let (k, v) = snapshot1(2, 11);
    pc.insert_snapshot(make_prompt(2, 11), k, v, 11, None);
    assert_eq!(pc.len(), 1, "予算超過のエントリが入った");
    assert_eq!(
        pc.entries()[0].k[0],
        before,
        "拒否された挿入が既存エントリを書き換えた"
    );
    assert_eq!(pc.total_weight(), 4, "拒否された挿入が予算を消費した");
    check_invariants(&pc, bpt, "after rejects");

    // 上限ちょうどは入る。既存 (4) + 6 = 10 で退避なし。
    insert1(&mut pc, 3, 6, 6);
    assert_eq!(pc.len(), 2);
    assert_eq!(pc.total_weight(), 10);
    assert!(pc.contains_prompt(&make_prompt(1, 4)));
    assert!(pc.contains_prompt(&make_prompt(3, 6)));

    // 予算 0 では何も入らない。
    let mut zero = PrefixCache::new(0, bpt);
    insert1(&mut zero, 4, 1, 1);
    assert!(zero.is_empty());
    check_invariants(&zero, bpt, "budget 0");
}

// ---------------------------------------------------------------------------
// 2. 同一 prompt の置き換えと LRU 更新
// ---------------------------------------------------------------------------

#[test]
fn insert_dedupe_replaces_in_place_and_refreshes_lru() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(12, bpt);
    insert1(&mut pc, 1, 4, 4); // A clock 1
    insert1(&mut pc, 2, 4, 4); // B clock 2
    insert1(&mut pc, 3, 4, 4); // C clock 3 (計 12)

    // A をより大きい kv_len (8) と別データで置き換え。index は 0 のまま。
    let idx_a = pc
        .entries()
        .iter()
        .position(|e| e.prompt == make_prompt(1, 4))
        .expect("A が居る");
    let (k, v) = snapshot1(77, 8);
    pc.insert_snapshot(make_prompt(1, 4), k, v, 8, None);
    assert_eq!(pc.len(), 2, "同一 prompt の置き換えで本数が増えた");
    let idx_after = pc
        .entries()
        .iter()
        .position(|e| e.prompt == make_prompt(1, 4))
        .expect("A が居る");
    assert_eq!(idx_a, idx_after, "置き換えで index が動いた");
    let e = &pc.entries()[idx_after];
    assert_eq!(e.kv_len, 8, "kv_len が置き換わっていない");
    assert_eq!(e.k[0][0], 77.5, "KV が置き換わっていない");
    assert_eq!(pc.total_weight(), 4 + 8);

    // 置き換えで予算超過 → 最も古い B が落ち、最近使った A と C が残る。
    assert!(
        pc.contains_prompt(&make_prompt(1, 4)),
        "最近使った A が落ちた"
    );
    assert!(pc.contains_prompt(&make_prompt(3, 4)), "C が落ちた");
    assert!(!pc.contains_prompt(&make_prompt(2, 4)), "B が残った");
    check_invariants(&pc, bpt, "after replace");
}

// ---------------------------------------------------------------------------
// 3. 最長接頭辞の総当たり一致 (ランダム)
// ---------------------------------------------------------------------------

#[test]
fn best_match_and_full_match_equal_bruteforce_under_random_churn() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(60, bpt);
    let mut rng = Rng::new(0x3047_0001);
    let mut hits = 0usize;
    let mut misses = 0usize;
    let mut full_hits = 0usize;

    for step in 0..400usize {
        let ctx = format!("step {step}");
        if rng.below(100) < 55 {
            let tag = rng.below(20) as u32;
            let plen = 1 + rng.below(8) as usize;
            let kv_len = plen + rng.below(4) as usize;
            insert1(&mut pc, tag, plen, kv_len);
        } else {
            let qlen = rng.below(11) as usize;
            let q: Vec<u32> = (0..qlen)
                .map(|_| rng.below(4) as u32 * 100 + rng.below(8) as u32)
                .collect();
            let got = pc.best_match(&q);
            assert_eq!(got, brute_best_match(&pc, &q), "{ctx}: best_match");
            if let Some((i, lcp)) = got {
                hits += 1;
                assert!(lcp <= pc.entries()[i].prompt.len());
                assert!(lcp <= q.len());
                assert!(lcp > 0);
                assert_eq!(
                    q[..lcp],
                    pc.entries()[i].prompt[..lcp],
                    "{ctx}: LCP が一致しない"
                );
            } else {
                misses += 1;
                assert!(
                    pc.entries().iter().all(|e| e.prompt.first() != q.first()),
                    "{ctx}: 共通接頭辞があるのに None"
                );
            }

            let got_full = pc.best_full_match(&q);
            assert_eq!(
                got_full,
                brute_best_full_match(&pc, &q),
                "{ctx}: best_full_match"
            );
            if let Some((i, lcp)) = got_full {
                full_hits += 1;
                assert_eq!(lcp, pc.entries()[i].prompt.len());
                assert_eq!(q[..lcp], pc.entries()[i].prompt[..], "{ctx}: 完全一致");
            }
        }
        check_invariants(&pc, bpt, &ctx);
    }

    assert!(
        hits > 0 && misses > 0 && full_hits > 0,
        "分岐が発火していない"
    );
}

// ---------------------------------------------------------------------------
// 4. 同点は挿入順で先のエントリ
// ---------------------------------------------------------------------------

#[test]
fn best_match_tie_keeps_earliest_index_and_touch_does_not_reorder() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(100, bpt);
    insert1(&mut pc, 1, 3, 3); // idx 0: [100,101,102]
    insert1(&mut pc, 2, 3, 3); // idx 1: [200,201,202]
    insert1(&mut pc, 3, 3, 3); // idx 2: [300,301,302]

    // 3 本とも LCP 1 で同点 → 最初の idx 0。
    let (i, lcp) = pc.best_match(&[100, 999]).unwrap();
    assert_eq!((i, lcp), (0, 1));
    // 先頭 2 トークンが同じエントリを 2 本作ると同点 LCP 2。
    insert1(&mut pc, 1, 4, 4); // idx 0 を置き換え (index 不変)
    insert1(&mut pc, 4, 4, 4); // idx 3: [400,401,402,403]
    let (i, lcp) = pc.best_match(&[100, 101, 777]).unwrap();
    assert_eq!((i, lcp), (0, 2), "置き換え後も index 0 が先");

    // touch しても entries の並びは変わらない (LRU は last_used のみ)。
    let order_before: Vec<Vec<u32>> = pc.entries().iter().map(|e| e.prompt.clone()).collect();
    pc.touch(3);
    let order_after: Vec<Vec<u32>> = pc.entries().iter().map(|e| e.prompt.clone()).collect();
    assert_eq!(order_before, order_after, "touch が並びを変えた");
    let (i, _) = pc.best_match(&[100, 101, 777]).unwrap();
    assert_eq!(i, 0, "touch 後の同点で先のエントリが選ばれない");
}

// ---------------------------------------------------------------------------
// 5. 接頭辞の境界とトークン極値
// ---------------------------------------------------------------------------

#[test]
fn prefix_boundaries_and_token_extremes_are_exact() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(100, bpt);

    // トークン 0 は「空 prompt」ではない (長さ 1 の有効なエントリ)。
    insert1(&mut pc, 0, 1, 1); // prompt [0]
    assert_eq!(pc.best_match(&[0]), Some((0, 1)));
    assert_eq!(pc.best_match(&[]), None, "空 query は None");

    // u32::MAX もそのまま比較される。
    let mut c = KvCache::new(1, KV_DIM, 64);
    fill_kv1(&mut c, 5, 3);
    let (k, v) = c.snapshot(3);
    pc.insert_snapshot(vec![u32::MAX, 0, u32::MAX], k, v, 3, None);
    let idx = pc
        .entries()
        .iter()
        .position(|e| e.prompt == vec![u32::MAX, 0, u32::MAX])
        .unwrap();
    assert_eq!(pc.best_match(&[u32::MAX]), Some((idx, 1)));
    assert_eq!(pc.best_match(&[u32::MAX, 0]), Some((idx, 2)));
    assert_eq!(
        pc.best_match(&[u32::MAX, 0, u32::MAX, 1]),
        Some((idx, 3)),
        "query が長い場合はエントリ全長で頭打ち"
    );
    assert_eq!(pc.best_full_match(&[u32::MAX, 0, u32::MAX]), Some((idx, 3)));
    assert_eq!(
        pc.best_full_match(&[u32::MAX, 0]),
        None,
        "短い query は完全一致にならない"
    );

    // 1 トークン違いはその位置で止まる。
    assert_eq!(pc.best_match(&[u32::MAX, 1]), Some((idx, 1)));
    check_invariants(&pc, bpt, "boundaries");
}

// ---------------------------------------------------------------------------
// 6. トークン指紋の衝突検証 (kv_snapshot)
// ---------------------------------------------------------------------------

/// `prompt_hash` の文書化された定義 (FNV-1a 64・長さを先に混ぜる・各トークンを
/// u64 LE で混ぜる) をそのまま実装した参照版。
fn reference_prompt_hash(tokens: &[u32]) -> u64 {
    fn fnv_bytes(mut h: u64, b: &[u8]) -> u64 {
        for &x in b {
            h ^= x as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        h
    }
    let mut h = fnv_bytes(FNV_OFFSET, &(tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        h = fnv_bytes(h, &(t as u64).to_le_bytes());
    }
    h
}

/// 語彙 {0,1,2,3}・長さ 0..=5 の全 1365 列で指紋が重複しないこと。
#[test]
fn prompt_hash_is_length_sensitive_and_collision_free_in_corpus() {
    let mut seqs: Vec<Vec<u32>> = Vec::new();
    for len in 0..=5usize {
        let total = 4usize.pow(len as u32);
        for mut code in 0..total {
            let mut s = Vec::with_capacity(len);
            for _ in 0..len {
                s.push((code % 4) as u32);
                code /= 4;
            }
            seqs.push(s);
        }
    }
    assert_eq!(seqs.len(), 1365);

    let mut seen: HashSet<u64> = HashSet::new();
    for s in &seqs {
        let h = kv_snapshot::prompt_hash(s);
        assert!(seen.insert(h), "指紋の衝突: {s:?}");
        // 決定性と、文書化された定義 (長さ込み FNV-1a 64) との一致。
        assert_eq!(h, kv_snapshot::prompt_hash(s));
        assert_eq!(h, reference_prompt_hash(s), "指紋の定義が変わった: {s:?}");
    }

    // 長さが違えば（前置きでも）指紋は違う。
    for s in &seqs {
        if s.len() < 5 {
            let mut longer = s.clone();
            longer.push(0);
            assert_ne!(
                kv_snapshot::prompt_hash(s),
                kv_snapshot::prompt_hash(&longer),
                "長さを混ぜていない: {s:?}"
            );
        }
    }

    // 順序に敏感 (先頭 2 トークンが異なる列を入れ替える)。
    for s in &seqs {
        if s.len() >= 2 && s[0] != s[1] {
            let mut r = s.clone();
            r.swap(0, 1);
            assert_ne!(
                kv_snapshot::prompt_hash(s),
                kv_snapshot::prompt_hash(&r),
                "順序を見ていない: {s:?}"
            );
        }
    }

    // 空列と [0] は別物。
    assert_ne!(
        kv_snapshot::prompt_hash(&[]),
        kv_snapshot::prompt_hash(&[0])
    );
}

// ---------------------------------------------------------------------------
// 7. 指紋不一致のスナップショットは復元先を変えない
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "denno-3047-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn snapshot_load_rejects_token_hash_mismatch_without_mutation() {
    const FP: u64 = 0x3047_3047_3047_3047;
    let dir = TempDir::new("hash");
    let prompt: Vec<u32> = vec![10, 20, 30, 40, 50];

    let mut src = KvCache::new(1, KV_DIM, 64);
    fill_kv1(&mut src, 6, prompt.len());
    let path = kv_snapshot::save(&src, prompt.len(), dir.path(), FP, &prompt, 0).expect("save");
    assert_eq!(
        path,
        kv_snapshot::snapshot_path_for(dir.path(), FP, &prompt)
    );
    // パスは (model 指紋, トークン指紋, n_tokens) の 3 要素を含む。
    let name = path.file_name().unwrap().to_str().unwrap().to_string();
    assert!(name.ends_with(".kvsnap"));
    assert_eq!(name.matches('-').count(), 2, "パスの要素数: {name}");

    let mut dst = KvCache::new(1, KV_DIM, 64);
    fill_kv1(&mut dst, 9, 3);
    let (k_before, v_before) = dst.kv_bufs_ref(0);
    let (k_before, v_before) = (k_before.to_vec(), v_before.to_vec());

    // 同長・1 トークン違い → PromptMismatch。
    let other: Vec<u32> = vec![10, 20, 30, 40, 51];
    assert_ne!(
        kv_snapshot::prompt_hash(&prompt),
        kv_snapshot::prompt_hash(&other)
    );
    let err = kv_snapshot::load(&mut dst, &path, FP, &other).unwrap_err();
    assert!(
        matches!(err, SnapshotError::PromptMismatch { .. }),
        "{err:?}"
    );

    // 前置き (短い方) は n_tokens も違うので拒否。
    let err = kv_snapshot::load(&mut dst, &path, FP, &prompt[..3]).unwrap_err();
    assert!(
        matches!(err, SnapshotError::PromptMismatch { .. }),
        "{err:?}"
    );

    // モデル指紋違いも拒否。
    let err = kv_snapshot::load(&mut dst, &path, FP ^ 1, &prompt).unwrap_err();
    assert!(
        matches!(err, SnapshotError::ModelMismatch { .. }),
        "{err:?}"
    );

    // どの拒否でも復元先は無変更。
    assert_eq!(dst.len(), 3, "拒否時に len が変わった");
    assert_eq!(dst.kv_bufs_ref(0).0, &k_before[..], "拒否時に K が変わった");
    assert_eq!(dst.kv_bufs_ref(0).1, &v_before[..], "拒否時に V が変わった");

    // 正しいプロンプトなら復元でき、行がビット一致する。
    assert!(kv_snapshot::load(&mut dst, &path, FP, &prompt).is_ok());
    assert_eq!(dst.len(), prompt.len());
    let (dk, _) = dst.kv_bufs_ref(0);
    for i in 0..prompt.len() {
        let (want_k, _) = expected_row(6, i);
        assert_eq!(&dk[i * KV_DIM..(i + 1) * KV_DIM], &want_k);
    }
}

// ---------------------------------------------------------------------------
// 8. 退避は「最近使われた suffix」を残す
// ---------------------------------------------------------------------------

#[test]
fn eviction_keeps_most_recent_suffix_and_respects_budget() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(20, bpt);
    for tag in 1..=5u32 {
        insert1(&mut pc, tag, 4, 4); // 各 4、計 20
    }
    pc.touch(0); // A: clock 6
    pc.touch(2); // C: clock 7
                 // last_used: A=6, B=2, C=7, D=4, E=5
    pc.set_max_tokens(14);
    // 14 以下になるまで最古から: B(2) を落として 16、D(4) を落として 12。
    assert_eq!(pc.total_weight(), 12);
    assert_eq!(pc.len(), 3);
    assert!(pc.contains_prompt(&make_prompt(1, 4)), "A が落ちた");
    assert!(pc.contains_prompt(&make_prompt(3, 4)), "C が落ちた");
    assert!(pc.contains_prompt(&make_prompt(5, 4)), "E が落ちた");
    assert!(!pc.contains_prompt(&make_prompt(2, 4)));
    assert!(!pc.contains_prompt(&make_prompt(4, 4)));
    check_invariants(&pc, bpt, "budget 14");

    // さらに 7 へ: 12 > 7 → E(5) → 8 > 7 → A(6) → 4。残るのは C だけ。
    pc.set_max_tokens(7);
    assert_eq!(pc.len(), 1);
    assert!(pc.contains_prompt(&make_prompt(3, 4)));
    assert_eq!(pc.total_weight(), 4);

    // 予算を上げても既存は消えない。
    pc.set_max_tokens(100);
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.total_weight(), 4);

    // 予算 0 は全捨て。
    pc.set_max_tokens(0);
    assert!(pc.is_empty());
    assert_eq!(pc.total_weight(), 0);
    check_invariants(&pc, bpt, "budget 0");

    // 予算ちょうど: [4,4,4] で 8 なら 2 本だけ残る。
    let mut pc2 = PrefixCache::new(12, bpt);
    for tag in 1..=3u32 {
        insert1(&mut pc2, tag, 4, 4);
    }
    pc2.set_max_tokens(8);
    assert_eq!(pc2.len(), 2);
    assert_eq!(pc2.total_weight(), 8);
    assert!(pc2.contains_prompt(&make_prompt(2, 4)));
    assert!(pc2.contains_prompt(&make_prompt(3, 4)));
}

// ---------------------------------------------------------------------------
// 9. 復元はコピー: 参照共有 (refcount) が存在しない
// ---------------------------------------------------------------------------

#[test]
fn restored_cache_is_independent_of_source_eviction_and_reuse() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(100, bpt);
    insert1(&mut pc, 1, 4, 6);
    let entry_k = pc.entries()[0].k[0].clone();
    let entry_v = pc.entries()[0].v[0].clone();

    let mut dst1 = KvCache::new(1, KV_DIM, 64);
    let mut dst2 = KvCache::new(1, KV_DIM, 64);
    assert!(pc.restore_into(0, 4, &mut dst1));
    assert!(pc.restore_into(0, 4, &mut dst2));

    // restore_into は &self: エントリは一切変わらない。
    assert_eq!(pc.entries()[0].k[0], entry_k);
    assert_eq!(pc.entries()[0].v[0], entry_v);

    // dst1 のバッファを直接書き換えても dst2 / エントリは変わらない。
    {
        let (k, v) = dst1.kv_bufs(0, 4);
        k[0] = -123.0;
        v[0] = 456.0;
    }
    assert_eq!(dst2.kv_bufs_ref(0).0[0], 1.5, "復元先どうしで共有している");
    assert_eq!(
        pc.entries()[0].k[0][0],
        1.5,
        "エントリと復元先で共有している"
    );

    // 元エントリを全退避しても復元済みキャッシュは無傷。
    pc.set_max_tokens(0);
    assert!(pc.is_empty());
    assert_eq!(dst2.len(), 4);
    let (dk, dv) = dst2.kv_bufs_ref(0);
    assert_eq!(&dk[..4 * KV_DIM], &entry_k[..4 * KV_DIM]);
    assert_eq!(&dv[..4 * KV_DIM], &entry_v[..4 * KV_DIM]);

    // 同じエントリを同じキャッシュへ reset 後に再復元しても同じ値。
    dst2.reset();
    let mut pc2 = PrefixCache::new(100, bpt);
    insert1(&mut pc2, 1, 4, 6);
    assert!(pc2.restore_into(0, 4, &mut dst2));
    assert_eq!(&dst2.kv_bufs_ref(0).0[..4 * KV_DIM], &entry_k[..4 * KV_DIM]);
    assert_eq!(&dst2.kv_bufs_ref(0).1[..4 * KV_DIM], &entry_v[..4 * KV_DIM]);
}

// ---------------------------------------------------------------------------
// 10. バイト計上 (KV + GDN 切り上げ)
// ---------------------------------------------------------------------------

#[test]
fn byte_accounting_matches_kv_bytes_and_gdn_ceiling() {
    // 2 層 (層 1 が GDN)。KV 層 1 本ぶんの bytes_per_token = 16。
    let mut src = KvCache::new(2, KV_DIM, 64);
    src.attach_gdn_slot(1, 3, 5); // conv 3 + ssm 5 = 8 f32 = 32B → 2 トークン
    assert_eq!(src.bytes_per_token(), BPT_1L);
    fill_kv1(&mut src, 3, 4);
    {
        let (conv, ssm) = src.gdn_state_mut(1).unwrap();
        conv.copy_from_slice(&[1.0, 2.0, 3.0]);
        ssm.copy_from_slice(&[0.5, -0.5, 1.5, -1.5, 2.5]);
    }
    let (k, v) = src.snapshot(4);
    let gdn = src.gdn_snapshot();
    assert!(gdn[1].is_some() && gdn[0].is_none());

    let bpt = src.bytes_per_token();
    let mut pc = PrefixCache::new(10, bpt);
    pc.insert_snapshot(make_prompt(3, 4), k, v, 4, Some(gdn.clone()));
    assert_eq!(pc.total_weight(), 4 + 2, "KV 4 + 状態 ceil(32/16)=2");
    // KV 層の実バイト数と一致し、GDN 層は空。
    let e = &pc.entries()[0];
    assert_eq!(e.k[0].len() * std::mem::size_of::<f32>() * 2, 4 * bpt);
    assert_eq!(e.k[1].len(), 0);
    assert_eq!(e.v[1].len(), 0);

    // ちょうど倍数 (conv 4 + ssm 4 = 32B) は 2、+1 要素 (36B) は 3。
    for (cl, sl, want) in [(4usize, 4usize, 2usize), (5, 4, 3)] {
        let mut c = KvCache::new(2, KV_DIM, 64);
        c.attach_gdn_slot(1, cl, sl);
        fill_kv1(&mut c, 8, 2);
        let (k, v) = c.snapshot(2);
        let g = c.gdn_snapshot();
        let mut p = PrefixCache::new(100, bpt);
        p.insert_snapshot(make_prompt(8, 2), k, v, 2, Some(g));
        assert_eq!(p.total_weight(), 2 + want, "GDN ({cl},{sl}) の切り上げ計上");
    }

    // KV のみのエントリは状態付きより軽い。
    let mut plain = PrefixCache::new(10, bpt);
    insert1(&mut plain, 3, 4, 4);
    assert_eq!(plain.total_weight(), 4);

    // 状態込みで上限超過は受理しない。
    let mut small = PrefixCache::new(5, bpt);
    let mut c = KvCache::new(2, KV_DIM, 64);
    c.attach_gdn_slot(1, 3, 5);
    fill_kv1(&mut c, 3, 4);
    small.insert_snapshot(
        make_prompt(3, 4),
        c.snapshot(4).0,
        c.snapshot(4).1,
        4,
        Some(c.gdn_snapshot()),
    );
    assert!(small.is_empty(), "重み 6 > 5 が受理された");
}

// ---------------------------------------------------------------------------
// 11. bytes_per_token = 0 のクランプと飽和 kv_len
// ---------------------------------------------------------------------------

#[test]
fn all_gdn_scale_clamps_and_saturated_kv_len_is_rejected() {
    // 全層 GDN のキャッシュは bytes_per_token = 0。PrefixCache は 1 にクランプ。
    let mut c = KvCache::new(1, KV_DIM, 64);
    c.attach_gdn_slot(0, 1, 1); // 2 f32 = 8B
    assert_eq!(c.bytes_per_token(), 0);
    c.advance(1);
    let (k, v) = c.snapshot(1);
    assert!(k[0].is_empty() && v[0].is_empty());
    let g = c.gdn_snapshot();

    let mut pc = PrefixCache::new(100, 0);
    pc.insert_snapshot(make_prompt(1, 1), k, v, 1, Some(g));
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.total_weight(), 1 + 8, "bpt 1 で 8 バイト = 8 トークン");
    check_invariants(&pc, 1, "all-gdn clamp");

    // 壊れた巨大 kv_len は飽和で予算超過になり、既存を壊さず拒否される。
    let before_k = pc.entries()[0].k[0].clone();
    let before_w = pc.total_weight();
    for bad in [usize::MAX, usize::MAX - 1, usize::MAX / 2] {
        pc.insert_snapshot(
            make_prompt(2, 2),
            vec![Vec::new()],
            vec![Vec::new()],
            bad,
            None,
        );
        assert_eq!(pc.len(), 1, "飽和 kv_len {bad} が入った");
        assert_eq!(pc.total_weight(), before_w);
        assert_eq!(pc.entries()[0].k[0], before_k);
    }
    check_invariants(&pc, 1, "saturated");

    // 飽和加算の実効性: kv_len が usize::MAX 近傍で GDN 換算 (8) を足すと
    // 通常の加算はラップして 3 になり受理されてしまう組み合わせ。
    let mut gc = KvCache::new(1, KV_DIM, 64);
    gc.attach_gdn_slot(0, 1, 1); // 8B → bpt 1 で 8 トークン
    gc.advance(1);
    let (gk, gv) = gc.snapshot(1);
    let gg = gc.gdn_snapshot();
    let mut pc3 = PrefixCache::new(100, 0);
    pc3.insert_snapshot(make_prompt(7, 1), gk, gv, usize::MAX - 4, Some(gg));
    assert!(
        pc3.is_empty(),
        "飽和加算がラップして巨大 kv_len が受理された"
    );

    // 通常キャッシュでも飽和域は拒否。
    let mut pc2 = PrefixCache::new(1000, BPT_1L);
    insert1(&mut pc2, 3, 2, 2);
    pc2.insert_snapshot(
        make_prompt(4, 2),
        vec![Vec::new()],
        vec![Vec::new()],
        usize::MAX,
        None,
    );
    assert_eq!(pc2.len(), 1);
    assert_eq!(pc2.total_weight(), 2);
}

// ---------------------------------------------------------------------------
// 12. GDN 部分復元 / 形状不一致は無変更で拒否
// ---------------------------------------------------------------------------

#[test]
fn restore_rejects_partial_gdn_and_shape_mismatch_without_mutation() {
    // 2 層・層 1 が GDN のエントリ。
    let mut src = KvCache::new(2, KV_DIM, 64);
    src.attach_gdn_slot(1, 3, 5);
    fill_kv1(&mut src, 4, 4);
    {
        let (conv, ssm) = src.gdn_state_mut(1).unwrap();
        conv.copy_from_slice(&[7.0, 8.0, 9.0]);
        ssm.copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    }
    let (k, v) = src.snapshot(4);
    let gdn = src.gdn_snapshot();
    let bpt = src.bytes_per_token();
    let mut pc = PrefixCache::new(100, bpt);
    pc.insert_snapshot(make_prompt(4, 4), k, v, 4, Some(gdn));

    let mut dst = KvCache::new(2, KV_DIM, 64);
    dst.attach_gdn_slot(1, 3, 5);
    fill_kv1(&mut dst, 9, 2);
    {
        let (conv, ssm) = dst.gdn_state_mut(1).unwrap();
        conv.copy_from_slice(&[0.25, 0.5, 0.75]);
        ssm.copy_from_slice(&[-1.0, -2.0, -3.0, -4.0, -5.0]);
    }
    let (k_before, v_before) = dst.kv_bufs_ref(0);
    let (k_before, v_before) = (k_before.to_vec(), v_before.to_vec());

    // 部分復元 (n < prompt 長) は拒否され、KV も GDN 状態も無変更。
    assert!(!pc.restore_into(0, 2, &mut dst));
    assert_eq!(dst.len(), 2);
    assert_eq!(dst.kv_bufs_ref(0).0, &k_before[..]);
    assert_eq!(dst.kv_bufs_ref(0).1, &v_before[..]);
    let (conv, ssm) = dst.gdn_state_ref(1).unwrap();
    assert_eq!(conv, [0.25, 0.5, 0.75]);
    assert_eq!(ssm, [-1.0, -2.0, -3.0, -4.0, -5.0]);

    // GDN スロット長が違う復元先も無変更で拒否。
    let mut dst2 = KvCache::new(2, KV_DIM, 64);
    dst2.attach_gdn_slot(1, 2, 2);
    fill_kv1(&mut dst2, 9, 1);
    let k2 = dst2.kv_bufs_ref(0).0.to_vec();
    assert!(!pc.restore_into(0, 4, &mut dst2));
    assert_eq!(dst2.len(), 1);
    assert_eq!(dst2.kv_bufs_ref(0).0, &k2[..]);

    // GDN 状態を持たないエントリを GDN キャッシュへは復元しない。
    let mut plain = KvCache::new(2, KV_DIM, 64);
    fill_kv1(&mut plain, 5, 3);
    let mut pc2 = PrefixCache::new(100, bpt);
    pc2.insert_snapshot(
        make_prompt(5, 3),
        plain.snapshot(3).0,
        plain.snapshot(3).1,
        3,
        None,
    );
    let mut dst3 = KvCache::new(2, KV_DIM, 64);
    dst3.attach_gdn_slot(1, 3, 5);
    fill_kv1(&mut dst3, 9, 1);
    let k3 = dst3.kv_bufs_ref(0).0.to_vec();
    assert!(!pc2.restore_into(0, 3, &mut dst3));
    assert_eq!(dst3.len(), 1);
    assert_eq!(dst3.kv_bufs_ref(0).0, &k3[..]);

    // 正常な境界復元は KV + 状態をペアで戻す。
    let mut dst4 = KvCache::new(2, KV_DIM, 64);
    dst4.attach_gdn_slot(1, 3, 5);
    assert!(pc.restore_into(0, 4, &mut dst4));
    let (conv, ssm) = dst4.gdn_state_ref(1).unwrap();
    assert_eq!(conv, [7.0, 8.0, 9.0]);
    assert_eq!(ssm, [1.0, 2.0, 3.0, 4.0, 5.0]);
}

// ---------------------------------------------------------------------------
// 13. 共有参照 (&PrefixCache) の並行読み取り
// ---------------------------------------------------------------------------

#[test]
fn shared_readers_see_consistent_prefixes_without_interior_mutation() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PrefixCache>();

    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(1000, bpt);
    for tag in 1..=16u32 {
        insert1(&mut pc, tag, 8, 8);
    }
    let pc = Arc::new(pc);

    // 各スレッドのクエリと期待値を先に確定する。
    let mut rng = Rng::new(0x3047_0002);
    let queries: Vec<Vec<u32>> = (0..64)
        .map(|_| {
            let tag = 1 + rng.below(20) as u32;
            let len = 1 + rng.below(10) as usize;
            make_prompt(tag, len)
        })
        .collect();
    let expected: Vec<Option<(usize, usize)>> = queries.iter().map(|q| pc.best_match(q)).collect();

    std::thread::scope(|s| {
        for t in 0..8usize {
            let pc = Arc::clone(&pc);
            let queries = &queries;
            let expected = &expected;
            s.spawn(move || {
                let mut dst = KvCache::new(1, KV_DIM, 64);
                for round in 0..200usize {
                    let qi = (round + t * 7) % queries.len();
                    let q = &queries[qi];
                    let got = pc.best_match(q);
                    assert_eq!(got, expected[qi], "thread {t} round {round}");
                    if let Some((idx, lcp)) = got {
                        dst.reset();
                        assert!(pc.restore_into(idx, lcp, &mut dst));
                        assert_eq!(dst.len(), lcp);
                        let e = &pc.entries()[idx];
                        assert_eq!(
                            &dst.kv_bufs_ref(0).0[..lcp * KV_DIM],
                            &e.k[0][..lcp * KV_DIM],
                            "thread {t}: 復元行が一致しない"
                        );
                    }
                }
            });
        }
    });

    // 読み取りだけではエントリも重みも変わらない。
    assert_eq!(pc.len(), 16);
    assert_eq!(pc.total_weight(), 16 * 8);
    check_invariants(&pc, bpt, "after concurrent reads");
}
