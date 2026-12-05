//! task 4319: マルチスロット (3..16) の radix 索引 (`KvRadix`) の深い
//! ストレス / プロパティ試験。
//!
//! `KvRadix` は `crates/denno-cli/src/kv_radix.rs` の `pub(crate)` 実装で、
//! denno-cli は bin クレートなので lib 経由では取り込めない。既存の
//! `crates/denno-cli/tests/kv_radix_edge_1601.rs` と同じく `#[path]` で
//! **実ファイルそのもの** を取り込み、写しではなく実装を叩く。
//!
//! 固定する契約:
//!
//! 1. 3..16 スロットで 500 回以上のランダムな挿入 / 複製 / 延長 / 分岐 /
//!    追い出し (空き) を行い、各ステップで
//!    - ノード数と総ラベル長が、独立に構築した参照トライと一致する
//!      (余剰ノード = orphan 0、辺の圧縮の正しさ)
//!    - `lcps` が総当りの最長共通前置きと全スロットで一致する
//!    を確認する。
//! 2. 同一プロンプト重複 / 空プロンプト / 空列 / 1 トークン / 長い共通
//!    前置き + 1 トークン分岐 / 全追い出し→再充填。
//! 3. `DENNO_KV_RADIX` の既定 on と明示 off の読み方が `KNOWN_ENV_DEFAULTS`
//!    の `on` と一致する。
//! 4. `evict_victim` の (lcp 最小, 最終使用が最古, index 最小) 順序を
//!    独立実装と突き合わせる。
//!
//! すべて CPU のみ・決定的・環境変数を書き換えない (`kv_radix_enabled` は
//! 値の文字列を直接渡す純関数なので、プロセスの env を触らない)。

#[path = "../../denno-cli/src/kv_radix.rs"]
mod kv_radix;

use std::collections::{BTreeMap, BTreeSet};

use denno_engine::gate_audit::KNOWN_ENV_DEFAULTS;
use kv_radix::{evict_victim, kv_radix_enabled, KvRadix};

// ---------------------------------------------------------------------------
// 決定的な擬似乱数 (xorshift64*)。テストの再現性のためだけに使う。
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

    /// `0..m` の値 (`m == 0` は 0)。
    fn below(&mut self, m: usize) -> usize {
        if m == 0 {
            0
        } else {
            (self.next() % m as u64) as usize
        }
    }
}

/// 語彙 `1..=vocab` の列。
fn gen_seq(rng: &mut Rng, len: usize, vocab: usize) -> Vec<u32> {
    (0..len).map(|_| 1 + rng.below(vocab) as u32).collect()
}

// ---------------------------------------------------------------------------
// 独立参照: 非圧縮トライから「圧縮トライのノード数 / 総ラベル長」を計算する。
// KvRadix の内部 (nodes / Node) は private なので、公開 API (node_count /
// total_tokens / lcps) だけを独立計算と突き合わせる。
// ---------------------------------------------------------------------------

#[derive(Default)]
struct RefTrie {
    /// 前置き -> 次トークンの集合。
    children: BTreeMap<Vec<u32>, BTreeSet<u32>>,
    /// 列そのもの (終端)。
    terminals: BTreeSet<Vec<u32>>,
}

impl RefTrie {
    fn build(seqs: &[Option<Vec<u32>>]) -> Self {
        let mut t = RefTrie::default();
        for s in seqs.iter().flatten() {
            t.terminals.insert(s.clone());
            for d in 0..s.len() {
                t.children.entry(s[..d].to_vec()).or_default().insert(s[d]);
            }
        }
        t
    }

    /// 圧縮トライでノードになる前置き: 根 / 終端 / 2 本以上に分岐する点。
    fn significant(&self) -> BTreeSet<Vec<u32>> {
        let mut cand: BTreeSet<Vec<u32>> = BTreeSet::new();
        cand.insert(Vec::new());
        cand.extend(self.children.keys().cloned());
        cand.extend(self.terminals.iter().cloned());
        cand.into_iter()
            .filter(|p| {
                p.is_empty()
                    || self.terminals.contains(p)
                    || self.children.get(p).map_or(false, |c| c.len() >= 2)
            })
            .collect()
    }

    fn node_count(&self) -> usize {
        self.significant().len()
    }

    fn total_tokens(&self) -> usize {
        let sig = self.significant();
        let mut total = 0usize;
        for p in &sig {
            if p.is_empty() {
                continue;
            }
            let mut anc = p.len() - 1;
            loop {
                if sig.contains(&p[..anc]) {
                    break;
                }
                assert!(anc > 0, "根は必ず significant");
                anc -= 1;
            }
            total += p.len() - anc;
        }
        total
    }
}

/// 総当りの最長共通前置き長 (試験側の独立実装)。
fn lcp_brute(a: &[u32], b: &[u32]) -> usize {
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i
}

fn radix_from(slots: &[Option<Vec<u32>>]) -> KvRadix {
    KvRadix::from_slots(slots.iter().map(|s| s.as_deref()))
}

/// 参照トライと `lcps` を突き合わせる。`full` のときは全スロット列の全前置きも
/// プローブに加える (orphan / 辺の分断の検出)。
fn check_invariants(slots: &[Option<Vec<u32>>], rng: &mut Rng, ctx: &str, full: bool) {
    let n = slots.len();
    let r = radix_from(slots);
    let reference = RefTrie::build(slots);

    assert_eq!(
        r.node_count(),
        reference.node_count(),
        "{ctx}: ノード数が参照トライと違う (orphan か辺の圧縮の破れ)"
    );
    assert_eq!(
        r.total_tokens(),
        reference.total_tokens(),
        "{ctx}: 総ラベル長が参照トライと違う (辺の分割 / 共有の破れ)"
    );

    let mut probes: Vec<Vec<u32>> = vec![Vec::new()];
    for s in slots.iter().flatten() {
        probes.push(s.clone());
        if full {
            for d in 0..=s.len() {
                probes.push(s[..d].to_vec());
            }
        }
    }
    // ランダムなプローブ (共通前置きの内外を突く)。
    for _ in 0..4 {
        let len = rng.below(28);
        probes.push(gen_seq(rng, len, 4));
    }

    for prompt in probes {
        let want: Vec<usize> = slots
            .iter()
            .map(|s| s.as_deref().map_or(0, |q| lcp_brute(q, &prompt)))
            .collect();
        assert_eq!(
            r.lcps(&prompt, n),
            want,
            "{ctx}: lcps が総当りと違う prompt={prompt:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. マルチスロットのランダム操作 (500 回以上)
// ---------------------------------------------------------------------------

#[test]
fn random_multislot_ops_preserve_trie_invariants() {
    let mut rng = Rng::new(0x4319_ABCD_1234_5678);
    let mut total_ops = 0usize;
    for &n_slots in &[3usize, 4, 5, 8, 16] {
        let mut slots: Vec<Option<Vec<u32>>> = vec![None; n_slots];
        for (i, slot) in slots.iter_mut().enumerate() {
            *slot = Some(gen_seq(&mut rng, 1 + i % 5, 3));
        }
        for step in 0..120 {
            let op = rng.below(5);
            let s = rng.below(n_slots);
            match op {
                // 新しい列を割り当てる (挿入)。
                0 => {
                    let len = rng.below(20);
                    slots[s] = Some(gen_seq(&mut rng, len, 4));
                }
                // 追い出し (空きスロット)。
                1 => slots[s] = None,
                // 同一列の複製 (重複プロンプト)。
                2 => {
                    let t = rng.below(n_slots);
                    slots[s] = slots[t].clone();
                }
                // 既存列の延長 (ターン追加)。
                3 => {
                    let t = rng.below(n_slots);
                    if let Some(base) = slots[t].clone() {
                        let mut v = base;
                        let extra = 1 + rng.below(6);
                        v.extend(gen_seq(&mut rng, extra, 4));
                        slots[s] = Some(v);
                    } else {
                        let len = rng.below(10);
                        slots[s] = Some(gen_seq(&mut rng, len, 4));
                    }
                }
                // 共通前置きから 1 トークン以上分岐させる。
                _ => {
                    let t = rng.below(n_slots);
                    if let Some(base) = slots[t].clone() {
                        let cut = rng.below(base.len() + 1);
                        let mut v = base[..cut].to_vec();
                        let extra_len = 1 + rng.below(5);
                        v.extend(gen_seq(&mut rng, extra_len, 4));
                        slots[s] = Some(v);
                    } else {
                        slots[s] = None;
                    }
                }
            }
            total_ops += 1;
            check_invariants(
                &slots,
                &mut rng,
                &format!("n={n_slots} step={step} op={op}"),
                step % 25 == 0,
            );
        }
    }
    assert!(
        total_ops >= 500,
        "操作回数が 500 未満: {total_ops} (task 4319 の前提)"
    );
}

// ---------------------------------------------------------------------------
// 2. 重複 / 空 / 1 トークン / 長い共通前置き / 全追い出し→再充填
// ---------------------------------------------------------------------------

/// 同一プロンプトを 8 スロットに重複させても 1 本のパスに圧縮される。
#[test]
fn duplicate_identical_prompts_share_one_path() {
    let seq: Vec<u32> = (1..=40).collect();
    let slots: Vec<Option<Vec<u32>>> = (0..8).map(|_| Some(seq.clone())).collect();
    let r = radix_from(&slots);
    assert_eq!(r.node_count(), 2, "根 + 1 パス");
    assert_eq!(r.total_tokens(), seq.len(), "共有分は 1 回だけ");
    assert_eq!(r.lcps(&seq, 8), vec![seq.len(); 8]);
    for d in 0..=seq.len() {
        assert_eq!(
            r.lcps(&seq[..d], 8),
            vec![d; 8],
            "前置き {d} の lcp がずれる"
        );
    }
}

/// 空プロンプト / 空列 / 全スロット空き。
#[test]
fn empty_prompt_empty_sequence_and_all_empty_slots() {
    // 全スロット空き: 根だけ。
    let none_slots: Vec<Option<Vec<u32>>> = vec![None; 5];
    let r = radix_from(&none_slots);
    assert_eq!(r.node_count(), 1);
    assert_eq!(r.total_tokens(), 0);
    assert_eq!(r.lcps(&[1, 2, 3], 5), vec![0; 5]);
    assert_eq!(r.lcps(&[], 5), vec![0; 5]);

    // 空列を 1 本持つ: 根がそのスロットを持つ (ノードは増えない)。
    let mut slots: Vec<Option<Vec<u32>>> = vec![None; 4];
    slots[0] = Some(Vec::new());
    slots[1] = Some(vec![7, 8, 9]);
    let r = radix_from(&slots);
    assert_eq!(r.node_count(), 2, "根 + [7,8,9]");
    assert_eq!(r.lcps(&[], 4), vec![0; 4], "空プロンプトは全 0");
    assert_eq!(r.lcps(&[7, 8], 4), vec![0, 2, 0, 0]);

    // 空プロンプトは常に全 0 (空列スロットも 0)。
    assert_eq!(r.lcps(&[], 4), vec![0; 4]);
}

/// 1 トークンのプロンプトは一致したスロットだけ 1。
#[test]
fn single_token_prompts() {
    let mut rng = Rng::new(0x1111_2222_3333_4444);
    for n_slots in 3..=16usize {
        // 語彙 1..=8 から重複ありで 1 トークン列を作る。
        let seqs: Vec<Vec<u32>> = (0..n_slots)
            .map(|_| vec![1 + rng.below(8) as u32])
            .collect();
        let slots: Vec<Option<Vec<u32>>> = seqs.iter().cloned().map(Some).collect();
        let r = radix_from(&slots);
        for tok in 1..=8u32 {
            let want: Vec<usize> = seqs
                .iter()
                .map(|s| if s[0] == tok { 1 } else { 0 })
                .collect();
            assert_eq!(r.lcps(&[tok], n_slots), want, "n={n_slots} tok={tok}");
            // プロンプトが続いても 1 で頭打ち。
            assert_eq!(r.lcps(&[tok, 99, 99], n_slots), want);
        }
    }
}

/// 1000 トークンの共通前置き + 1 トークン分岐。
#[test]
fn long_shared_prefix_single_token_divergence() {
    let prefix: Vec<u32> = (0..1000).map(|i| (i % 7) as u32 + 1).collect();
    let mut a = prefix.clone();
    a.push(100);
    let mut b = prefix.clone();
    b.push(200);
    let mut c = prefix.clone();
    c.push(100); // a と同一 (重複)
    let slots = vec![Some(a.clone()), Some(b.clone()), Some(c.clone()), None];
    let r = radix_from(&slots);
    assert_eq!(r.node_count(), 1 + 1 + 2, "根 + 共通前置き + 2 分岐先");
    assert_eq!(r.total_tokens(), 1000 + 1 + 1);
    assert_eq!(r.lcps(&a, 4), vec![1001, 1000, 1001, 0]);
    assert_eq!(r.lcps(&b, 4), vec![1000, 1001, 1000, 0]);
    // 共通前置きちょうど。
    assert_eq!(r.lcps(&prefix, 4), vec![1000, 1000, 1000, 0]);
    // 1000 トークン目で分岐するプロンプト。
    let mut p = prefix.clone();
    p.push(300);
    assert_eq!(r.lcps(&p, 4), vec![1000, 1000, 1000, 0]);
}

/// 全追い出し (全 None) → 再充填で索引が完全に作り直される。
#[test]
fn full_eviction_then_refill_cycle() {
    let mut rng = Rng::new(0xDEAD_BEEF_4319_0001);
    let n = 6usize;
    let mut slots: Vec<Option<Vec<u32>>> = (0..n)
        .map(|i| Some(gen_seq(&mut rng, 1 + i % 4, 3)))
        .collect();
    // 最初の充填。
    check_invariants(&slots, &mut rng, "initial", true);
    // 全追い出し。
    for s in slots.iter_mut() {
        *s = None;
    }
    let r = radix_from(&slots);
    assert_eq!(r.node_count(), 1);
    assert_eq!(r.total_tokens(), 0);
    assert_eq!(r.lcps(&[1, 2, 3], n), vec![0; n]);
    // 再充填 (前の索引の残骸が混ざらないこと)。
    for (i, slot) in slots.iter_mut().enumerate() {
        *slot = Some(gen_seq(&mut rng, 2 + i, 4));
    }
    check_invariants(&slots, &mut rng, "refilled", true);
}

// ---------------------------------------------------------------------------
// 3. スケール / 順序非依存 / 前置きプローブ
// ---------------------------------------------------------------------------

/// 3..16 スロットが共通 system 前置き + 固有の続きを持つときの圧縮。
#[test]
fn scale_three_to_sixteen_slots_share_system_prefix() {
    let sys: Vec<u32> = (200..400).collect();
    for n in 3..=16usize {
        let seqs: Vec<Vec<u32>> = (0..n)
            .map(|i| {
                let mut v = sys.clone();
                v.push(1000 + i as u32);
                v.extend((0..(i % 5)).map(|k| 2000 + k as u32));
                v
            })
            .collect();
        let slots: Vec<Option<Vec<u32>>> = seqs.iter().cloned().map(Some).collect();
        let r = radix_from(&slots);
        // 根 + 共通前置き 1 + 各スロットの固有尾部 n (尾部は先頭トークンで分岐)。
        assert_eq!(r.node_count(), 1 + 1 + n, "n={n}");
        let expected_tokens = sys.len() + n + (0..n).map(|i| i % 5).sum::<usize>();
        assert_eq!(r.total_tokens(), expected_tokens, "n={n}");
        assert_eq!(r.lcps(&sys, n), vec![sys.len(); n], "n={n}");
        for (i, s) in seqs.iter().enumerate() {
            let mut want = vec![sys.len(); n];
            want[i] = s.len();
            assert_eq!(r.lcps(s, n), want, "n={n} i={i}");
        }
    }
}

/// 挿入順を変えても木の形 (ノード数 / 総ラベル長) と lcps は変わらない。
#[test]
fn insertion_order_is_irrelevant() {
    let mut rng = Rng::new(0x0BAD_F00D_4319_0002);
    for n in [3usize, 7, 16] {
        let seqs: Vec<Vec<u32>> = (0..n)
            .map(|_| {
                let len = rng.below(12);
                gen_seq(&mut rng, len, 3)
            })
            .collect();
        let mut base = KvRadix::new();
        for (i, s) in seqs.iter().enumerate() {
            base.insert(s, i);
        }
        // 逆順 + 決定的シャッフルで入れ直す。
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let mut shuffled = KvRadix::new();
        for &i in &order {
            shuffled.insert(&seqs[i], i);
        }
        assert_eq!(base.node_count(), shuffled.node_count(), "n={n}");
        assert_eq!(base.total_tokens(), shuffled.total_tokens(), "n={n}");
        for _ in 0..50 {
            let len = rng.below(16);
            let prompt = gen_seq(&mut rng, len, 3);
            assert_eq!(base.lcps(&prompt, n), shuffled.lcps(&prompt, n), "n={n}");
        }
    }
}

/// 全スロット列の全前置きで、そのスロットの lcp が前置き長以上になる
/// (パスが根から途切れていない = parent/child 連鎖の健全性)。
#[test]
fn every_stored_prefix_is_reachable() {
    let mut rng = Rng::new(0x5151_6262_7373_8484);
    for n in [3usize, 9, 16] {
        let slots: Vec<Option<Vec<u32>>> = (0..n)
            .map(|i| {
                if i % 7 == 6 {
                    None
                } else {
                    let len = rng.below(15);
                    Some(gen_seq(&mut rng, len, 4))
                }
            })
            .collect();
        let r = radix_from(&slots);
        for (i, s) in slots.iter().enumerate() {
            let Some(s) = s else { continue };
            for d in 0..=s.len() {
                let l = r.lcps(&s[..d], n);
                assert!(
                    l[i] >= d,
                    "n={n} slot={i} prefix={d}: 到達できない (parent/child 破れ)"
                );
            }
        }
    }
}

/// 索引より大きい / 小さい `n_slots` を渡しても panic しない。
#[test]
fn lcps_tolerates_mismatched_n_slots() {
    let slots = vec![Some(vec![1u32, 2, 3]), Some(vec![1, 2, 4]), Some(vec![9])];
    let r = radix_from(&slots);
    // 実際より少ない n_slots: 範囲外スロットは無視され、長さは n_slots。
    let l = r.lcps(&[1, 2, 3], 2);
    assert_eq!(l, vec![3, 2]);
    // 実際より多い n_slots: 余りは 0。
    let l = r.lcps(&[1, 2, 3], 5);
    assert_eq!(l, vec![3, 2, 0, 0, 0]);
    // n_slots == 0。
    assert_eq!(r.lcps(&[1, 2, 3], 0), Vec::<usize>::new());
}

// ---------------------------------------------------------------------------
// 4. ランダム列の lcps プロパティ (操作列とは独立)
// ---------------------------------------------------------------------------

#[test]
fn lcps_property_fuzz_matches_bruteforce() {
    let mut rng = Rng::new(0xFACE_4319_0000_0003);
    for trial in 0..200 {
        let n = 3 + rng.below(14); // 3..=16
        let slots: Vec<Option<Vec<u32>>> = (0..n)
            .map(|_| {
                if rng.below(6) == 0 {
                    None
                } else {
                    let len = rng.below(24);
                    Some(gen_seq(&mut rng, len, 3))
                }
            })
            .collect();
        let r = radix_from(&slots);
        for _ in 0..10 {
            let len = rng.below(28);
            let prompt = gen_seq(&mut rng, len, 3);
            let want: Vec<usize> = slots
                .iter()
                .map(|s| s.as_deref().map_or(0, |q| lcp_brute(q, &prompt)))
                .collect();
            assert_eq!(r.lcps(&prompt, n), want, "trial={trial}");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. 追い出し順序 (独立実装と突き合わせ)
// ---------------------------------------------------------------------------

/// 独立実装: (lcp, used_at, index) の辞書式最小。
fn evict_reference(lcps: &[usize], used_at: &[u64]) -> Option<usize> {
    assert_eq!(lcps.len(), used_at.len());
    (0..lcps.len()).min_by_key(|&i| (lcps[i], used_at[i], i))
}

#[test]
fn evict_victim_matches_independent_reference() {
    let mut rng = Rng::new(0xE717_4319_0000_0004);
    for trial in 0..500 {
        let n = rng.below(17); // 0..=16
        let lcps: Vec<usize> = (0..n).map(|_| rng.below(6)).collect();
        let used_at: Vec<u64> = (0..n).map(|_| rng.below(5) as u64).collect();
        assert_eq!(
            evict_victim(&lcps, &used_at),
            evict_reference(&lcps, &used_at),
            "trial={trial} lcps={lcps:?} used={used_at:?}"
        );
    }
}

#[test]
fn evict_victim_edge_cases() {
    assert_eq!(evict_victim(&[], &[]), None);
    assert_eq!(evict_victim(&[7], &[3]), Some(0));
    // 最短 lcp を先に。
    assert_eq!(evict_victim(&[5, 0, 5], &[1, 2, 3]), Some(1));
    // 同 lcp なら最終使用が最古。
    assert_eq!(evict_victim(&[4, 4, 4], &[9, 2, 5]), Some(1));
    // 同 lcp・同 used_at なら index 最小。
    assert_eq!(evict_victim(&[4, 4, 4], &[7, 7, 7]), Some(0));
    // 全 0 でも index 0。
    assert_eq!(evict_victim(&[0, 0], &[0, 0]), Some(0));
}

// ---------------------------------------------------------------------------
// 6. DENNO_KV_RADIX の既定 on とトグル
// ---------------------------------------------------------------------------

#[test]
fn kv_radix_enabled_default_on_and_explicit_off() {
    // 未設定・空・typo は既定 (on)。
    for v in [None, Some(""), Some("  "), Some("typo"), Some("2")] {
        assert!(kv_radix_enabled(v), "v={v:?} は既定 on のはず");
    }
    // on の綴り。
    for v in ["1", "true", "TRUE", "yes", "on", " On "] {
        assert!(kv_radix_enabled(Some(v)), "v={v:?} は on のはず");
    }
    // off の綴り (この 4 つだけ)。
    for v in ["0", "false", "FALSE", "no", "off", " OFF "] {
        assert!(!kv_radix_enabled(Some(v)), "v={v:?} は off のはず");
    }
}

#[test]
fn kv_radix_default_matches_known_env_defaults() {
    let found = KNOWN_ENV_DEFAULTS
        .iter()
        .find(|(name, _)| *name == "DENNO_KV_RADIX")
        .map(|(_, default)| *default);
    assert_eq!(
        found,
        Some("on"),
        "KNOWN_ENV_DEFAULTS の DENNO_KV_RADIX が on でない: {found:?}"
    );
    // 台帳の "on" と実装の既定 (None -> true) が一致する。
    assert!(kv_radix_enabled(None), "台帳は on だが実装の既定が off");
}
