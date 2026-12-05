//! task 4274: expert キャッシュ (LRU / slab) と人気順・使用回数ファイルの
//! 敵対的な境界と並行性を固定する。
//!
//! CPU のみ。GPU / CUDA / 実モデル / 固定ポートは一切使わない。一時ファイルは
//! `CARGO_TARGET_TMPDIR` の下にテストごとに作り、[`TempDir`] が Drop で消す。
//!
//! 見るもの:
//! 1. 容量 0 / 1 スロット / `usize::MAX` 近傍の予算で panic せず、`used > cap`
//!    にならない (桁溢れを「小さい要求」と誤認しない)。
//! 2. 外部予約 (pinned) は追い出されず、二重返却・過大返却で `pinned` が
//!    アンダーフローしない。
//! 3. TinyLFU の頻度ゲートと抽選追い出しが、全鍵削除後の stale な母集団でも
//!    必ず 1 本追い出して上限を守る。
//! 4. slab のアラインメント / 1 スロット / `usize::MAX` 近傍のスロット。
//! 5. 4 スレッド x 200 操作の同時 lookup / insert / evict / stats 更新と、
//!    slab の同時 alloc / drop (deadlock も panic もしない)。
//! 6. 0 バイト・切り詰め・識別子違い・過大ヘッダ・非有限バイト列の
//!    `dnnoexps-*.bin` / `pop-dnnoexps-*.bin` が panic せず Err / fallback に
//!    なり、`.tmp` の残骸を残さない。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use denno_engine::model::cache_policy::CachePolicy;
use denno_engine::model::exp_stats;
use denno_engine::model::expert_slab::{
    align_up, chunk_bytes, slack_ok_with, slot_layout, Slab, DEFAULT_CHUNK_MB, SLOT_ALIGN,
};
use denno_engine::model::expert_vram::{LruError, VramLru};
use denno_engine::model::pop_init::{self, Profile, Source};

// ---------------------------------------------------------------------------
// 一時ディレクトリ (Drop で消す)
// ---------------------------------------------------------------------------

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("denno-4274-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).expect("一時ディレクトリを作れない");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn list_names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    v.sort();
    v
}

fn tmp_files(dir: &Path) -> Vec<String> {
    list_names(dir)
        .into_iter()
        .filter(|n| n.contains(".tmp."))
        .collect()
}

fn sample_counts() -> exp_stats::Counts {
    let mut c = exp_stats::Counts::zeros("modelA", 3_072_000, 3, 4);
    c.fingerprint = 0x0123_4567_89ab_cdef;
    c.cells = vec![0, 3, 0, 1, 5, 0, 2, 0, 0, 0, 9, 4];
    c
}

fn sample_profile() -> Profile {
    Profile {
        n_layer: 3,
        n_expert: 4,
        ranks: vec![vec![1, 3], vec![2], vec![]],
    }
}

// ---------------------------------------------------------------------------
// 1. 容量の境界 (LRU)
// ---------------------------------------------------------------------------

/// cap = 0 は正のバイトを載せず、0 バイトは載る。追い出しも桁溢れもしない。
#[test]
fn lru_zero_capacity_rejects_positive_bytes_without_panic() {
    let mut c: VramLru<u16, u32> = VramLru::new(0);
    assert_eq!(c.cap_bytes(), 0);
    for want in [1usize, 4096, usize::MAX] {
        assert!(
            matches!(c.make_room(want), Err(LruError::TooBig { .. })),
            "cap=0 で {want} バイトの余地ができた"
        );
        assert_eq!(c.used_bytes(), 0, "cap=0 で使用量が増えた");
        assert_eq!(c.len(), 0, "cap=0 で常駐した");
    }
    // 0 バイトは予算を消費しないので載ってよい。
    assert!(c.make_room(0).expect("0 バイトの余地").is_empty());
    c.insert(7, 0, 70);
    assert_eq!((c.len(), c.used_bytes()), (1, 0));
    // 正のバイトは 0 バイトの常駐を追い出さずに拒否する。
    assert!(c.make_room(1).is_err());
    assert_eq!(c.len(), 1, "TooBig なのに追い出した");
    assert!(c.used_bytes() <= c.cap_bytes());
}

/// cap = 1 は常に 1 本だけ。追い出し回数も操作数から決まる。
#[test]
fn lru_one_slot_keeps_single_entry_and_bounds_used() {
    let mut c: VramLru<u16, u32> = VramLru::new(1);
    for k in 0..6u16 {
        let ev = c.make_room_for(&k, 1).expect("1 バイトは載る");
        assert!(ev.len() <= 1, "1 スロットで {ev:?} 本追い出した");
        c.insert(k, 1, k as u32);
        assert_eq!(c.len(), 1, "k={k}: 常駐が 1 本でない");
        assert_eq!(c.used_bytes(), 1);
        assert!(c.used_bytes() <= c.cap_bytes());
    }
    assert_eq!(c.stats().evictions, 5);
    assert_eq!(c.stats().misses, 6);
}

/// `usize::MAX` 近傍の予算でも used > cap にならず、加算溢れは TooBig。
#[test]
fn lru_near_usize_max_budget_edges() {
    let mut c: VramLru<u16, u32> = VramLru::new(usize::MAX);

    // pinned があると bytes + pinned が溢れる要求は必ず TooBig (追い出さない)。
    c.reserve_pinned(1).expect("1 バイトの予約");
    assert_eq!(c.pinned_bytes(), 1);
    assert!(
        c.make_room(usize::MAX).is_err(),
        "pinned + usize::MAX の溢れを通過した"
    );
    assert_eq!(c.stats().oversize, 1);
    assert_eq!(c.pinned_bytes(), 1, "失敗した要求で pinned が動いた");
    c.release_pinned(1);
    assert_eq!(c.pinned_bytes(), 0);

    // ちょうど上限の 1 本は載り、次の 1 バイトでその 1 本を追い出す。
    let ev = c.make_room(usize::MAX).expect("上限ちょうどは載る");
    assert!(ev.is_empty());
    c.insert(0, usize::MAX, 0);
    assert_eq!(c.used_bytes(), usize::MAX);
    assert!(c.used_bytes() <= c.cap_bytes());
    assert_eq!(c.total_bytes(), usize::MAX);

    let ev = c.make_room(1).expect("1 バイトの余地");
    assert_eq!(ev.len(), 1, "上限の 1 本を追い出していない: {ev:?}");
    assert_eq!(ev[0].0, 0);
    assert_eq!(c.used_bytes(), 0);
    c.insert(1, 1, 1);
    assert_eq!(c.used_bytes(), 1);
    assert!(c.used_bytes() <= c.cap_bytes());
}

// ---------------------------------------------------------------------------
// 2. pinned / unpin の不変条件
// ---------------------------------------------------------------------------

/// 外部予約は LRU の追い出しで消えず、`used + pinned <= cap` を保つ。
#[test]
fn pinned_reserve_evicts_entries_but_never_pinned() {
    let cap = 100usize;
    let mut c: VramLru<u16, u32> = VramLru::new(cap);
    for k in 0..3u16 {
        c.make_room_for(&k, 30).unwrap();
        c.insert(k, 30, k as u32);
    }
    assert_eq!((c.used_bytes(), c.pinned_bytes()), (90, 0));

    let ev = c.reserve_pinned(60).expect("60 バイトの予約");
    // 90 + 60 > 100 なので 2 本 (古い 0, 1) を追い出す。
    let ids: Vec<u16> = ev.iter().map(|(k, _)| *k).collect();
    assert_eq!(ids, vec![0, 1], "追い出した順が違う: {ev:?}");
    assert_eq!(c.pinned_bytes(), 60, "予約が計上されていない");
    assert_eq!(c.used_bytes(), 30);
    assert!(c.total_bytes() <= c.cap_bytes());

    // 予約中でも entries は入るぶんだけ載り、pinned は 1 バイトも減らない。
    let ev = c.make_room(20).expect("20 バイトの余地");
    assert_eq!(ev.len(), 1, "残り 1 本を追い出していない: {ev:?}");
    assert_eq!(ev[0].0, 2);
    assert_eq!(c.pinned_bytes(), 60, "追い出しで pinned が減った");
    c.insert(9, 20, 9);
    assert!(c.total_bytes() <= c.cap_bytes());
    assert_eq!(c.pinned_bytes(), 60);
}

/// 二重返却・未知バイト数の返却で pinned がアンダーフローしない。
#[test]
fn release_pinned_twice_or_over_release_does_not_underflow() {
    let mut c: VramLru<u16, u32> = VramLru::new(1000);
    c.reserve_pinned(100).unwrap();
    assert_eq!(c.pinned_bytes(), 100);
    c.release_pinned(100);
    assert_eq!(c.pinned_bytes(), 0);
    // 二重 (未知) 返却。
    c.release_pinned(100);
    assert_eq!(c.pinned_bytes(), 0, "二重返却で負 (回り込み) になった");
    // 借りていない量の返却。
    c.release_pinned(usize::MAX);
    assert_eq!(c.pinned_bytes(), 0);
    assert_eq!(c.total_bytes(), 0);
    assert!(c.total_bytes() <= c.cap_bytes());
}

// ---------------------------------------------------------------------------
// 3. TinyLFU / 抽選追い出し
// ---------------------------------------------------------------------------

/// 冷たい候補は頻度ゲートで拒否され、常駐を 1 本も追い出さない。
#[test]
fn tinylfu_rejects_cold_candidate_without_evicting() {
    let mut c: VramLru<u16, u32> = VramLru::with_policy(10, CachePolicy::TinyLfu);
    c.make_room_for(&1, 10).unwrap();
    c.insert(1, 10, 1);
    // 温かい鍵は何度も使う (推定頻度を上げる)。
    for _ in 0..8 {
        assert!(c.get_mut(&1).is_some());
    }
    let hot = c.freq_of(&1);
    assert!(hot > 1, "温かい鍵の頻度が上がっていない: {hot}");

    match c.make_room_for(&2, 10) {
        Err(LruError::Rejected {
            key_freq,
            victim_freq,
        }) => {
            assert_eq!(key_freq, 1, "候補の頻度");
            assert_eq!(victim_freq, hot, "犠牲者の頻度");
        }
        other => panic!("冷たい候補が拒否されなかった: {other:?}"),
    }
    assert_eq!(c.len(), 1, "拒否なのに追い出した");
    assert_eq!(c.used_bytes(), 10);
    assert!(c.peek(&1).is_some());
    assert_eq!(c.stats().admission_rejects, 1);
    assert_eq!(c.stats().evictions, 0);
}

/// 母集団 (ring) が消えた鍵だらけでも、抽選は必ず常駐 1 本を追い出す。
#[test]
fn tinylfu_sampled_ring_with_all_deleted_entries_still_frees() {
    for live in [0u16, 1, 50, 999] {
        let mut c: VramLru<u16, u32> = VramLru::with_policy_sample(1000, CachePolicy::TinyLfu, 64);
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
        // 予算を 0 に縮める → 唯一の常駐を必ず追い出す必要がある。
        c.set_cap(0);
        let ev = c.make_room(0).expect("0 バイトの余地は作れる");
        assert_eq!(c.used_bytes(), 0, "live={live}: 抽選が外れて容量超過");
        assert_eq!(c.len(), 0, "live={live}: 常駐が残った");
        assert_eq!(ev.len(), 1);
        assert!(c.used_bytes() <= c.cap_bytes());
    }
}

// ---------------------------------------------------------------------------
// 4. slab のアラインメント / スロット境界
// ---------------------------------------------------------------------------

/// 切り上げは 0 を 0 のまま、`usize::MAX` 近傍は飽和し、レイアウトも溢れない。
#[test]
fn slab_alignment_edges_saturate_without_panic() {
    assert_eq!(align_up(0), 0);
    assert_eq!(align_up(1), SLOT_ALIGN);
    assert_eq!(align_up(SLOT_ALIGN - 1), SLOT_ALIGN);
    assert_eq!(align_up(SLOT_ALIGN), SLOT_ALIGN);
    assert_eq!(align_up(SLOT_ALIGN + 1), 2 * SLOT_ALIGN);
    assert_eq!(align_up(usize::MAX), usize::MAX, "切り上げが wrap した");
    // `usize::MAX - SLOT_ALIGN` はちょうど切り上げられる (飽和しない)。
    let near = usize::MAX - SLOT_ALIGN;
    let up = align_up(near);
    assert_eq!(up % SLOT_ALIGN, 0);
    assert!(up >= near && up - near < SLOT_ALIGN);

    let (o, total) = slot_layout([1, 1, 1]);
    assert_eq!(o, [0, SLOT_ALIGN, 2 * SLOT_ALIGN]);
    assert_eq!(total, 3 * SLOT_ALIGN);
    assert_eq!(total % SLOT_ALIGN, 0);

    // 3 行列すべて `usize::MAX` でも wrap せず `usize::MAX` に飽和する。
    let (o, total) = slot_layout([usize::MAX, usize::MAX, usize::MAX]);
    assert_eq!(o, [0, usize::MAX, usize::MAX]);
    assert_eq!(total, usize::MAX);
    assert!(o[1] >= o[0] && o[2] >= o[1] && total >= o[2]);

    // 余り使い回しの判定も 0 除算・桁溢れをしない。
    assert!(slack_ok_with(usize::MAX, usize::MAX, 100));
    // 100% は「余り = 要求」まで許す。境界の 1 バイトで真偽が分かれる
    // (saturating_mul だとここが過小評価されて拒否されていた)。
    assert!(slack_ok_with(usize::MAX, usize::MAX / 2 + 1, 100));
    assert!(!slack_ok_with(usize::MAX, usize::MAX / 2, 100));
    assert!(!slack_ok_with(usize::MAX / 2, usize::MAX, 100));
    assert!(!slack_ok_with(0, 0, 50));
}

/// 0 バイトのスロットは Err、チャンクより大きい 1 スロットは 1 本ずつ。
#[test]
fn slab_zero_and_oversized_single_slot() {
    let s: Slab<u32> = Slab::new();
    assert!(s.alloc(0, |_| Ok(1)).is_err(), "0 バイトが通った");
    assert_eq!(s.chunk_count(), 0);

    // チャンク 1 本より大きいスロットは n_slots = 1。
    let big = chunk_bytes().saturating_add(SLOT_ALIGN);
    let a = s.alloc(big, |_| Ok(1)).expect("1 スロット");
    assert_eq!(a.n_slots(), 1);
    assert_eq!(a.slot_bytes(), big);
    assert_eq!(a.offset(), 0);
    let b = s.alloc(big, |_| Ok(2)).expect("次のチャンク");
    assert_eq!(b.n_slots(), 1);
    assert_ne!(a.handle(), b.handle());
    let (used, total) = s.slots();
    assert_eq!((used, total), (2, 2));
    let (_chunks, allocated, used_b, idle) = s.usage();
    assert!(used_b <= allocated);
    assert_eq!(idle, allocated - used_b);
    drop((a, b));
    assert!(s.release_empty(usize::MAX) > 0);
    assert_eq!(s.allocated_bytes(), 0, "空チャンクが残った");
    assert_eq!(s.chunk_count(), 0);
}

/// `usize::MAX` のスロットでも確保・会計・解放が panic しない。
#[test]
fn slab_near_usize_max_slot_is_bounded() {
    let s: Slab<u32> = Slab::new();
    let a = s
        .alloc(usize::MAX, |_| Ok(1))
        .expect("usize::MAX の 1 スロット");
    assert_eq!(a.n_slots(), 1);
    assert_eq!(a.offset(), 0);
    assert_eq!(a.slot_bytes(), usize::MAX);
    assert_eq!(a.chunk_bytes(), usize::MAX);
    assert_eq!(s.allocated_bytes(), usize::MAX);
    let b = s.alloc(usize::MAX, |_| Ok(2)).expect("2 本目");
    assert_eq!(s.chunk_count(), 2);
    // 合計は飽和する (wrap して小さい値にならない)。
    assert_eq!(s.allocated_bytes(), usize::MAX);
    let (_chunks, allocated, used, idle) = s.usage();
    assert!(used <= allocated);
    assert_eq!(idle, allocated - used);
    drop((a, b));
    let freed = s.release_empty(usize::MAX);
    assert_eq!(freed, usize::MAX, "解放量が飽和していない");
    assert!(s.chunk_count() <= 1);
    // 1 回の release_empty は必要量で止まるので、残りも明示的に返す。
    if s.chunk_count() > 0 {
        assert!(s.release_empty(usize::MAX) > 0);
    }
    assert_eq!(s.allocated_bytes(), 0);
    assert_eq!(s.chunk_count(), 0);
}

// ---------------------------------------------------------------------------
// 5. 並行性
// ---------------------------------------------------------------------------

/// 4 スレッド x 200 操作の alloc / drop が漏れも二重解放も起こさない。
#[test]
fn slab_concurrent_alloc_drop_stress_leaves_no_chunks() {
    let slab: Arc<Slab<u32>> = Arc::new(Slab::new());
    let mut hs = Vec::new();
    for t in 0..4u32 {
        let slab = Arc::clone(&slab);
        hs.push(std::thread::spawn(move || {
            for i in 0..200u32 {
                let slot = slab
                    .alloc(4096, |bytes| {
                        assert_eq!(bytes % SLOT_ALIGN, 0, "チャンクがスロットの整数倍でない");
                        Ok(t * 1000 + i)
                    })
                    .expect("alloc");
                assert!(slot.idx() < slot.n_slots(), "スロット番号が範囲外");
                assert_eq!(slot.offset() % SLOT_ALIGN, 0, "オフセットが未整列");
                assert!(slot.slot_bytes() >= 4096);
                // たまに 2 本保持して free リストの競合を広げる。
                if i % 7 == 0 {
                    let second = slab.alloc(4096, |_| Ok(7)).expect("alloc2");
                    drop(second);
                }
                drop(slot);
            }
        }));
    }
    for h in hs {
        h.join().expect("スレッドが panic した");
    }
    // 全スロットが返っているので、空チャンクはすべて解放できる。
    let freed = slab.release_empty(usize::MAX);
    assert!(freed > 0, "チャンクが 1 本も無い (テストが空回り)");
    assert_eq!(slab.allocated_bytes(), 0, "解放漏れ");
    assert_eq!(slab.chunk_count(), 0);
    assert_eq!(slab.slots(), (0, 0));
    assert_eq!(slab.usage(), (0, 0, 0, 0));
}

/// 4 スレッド x 200 操作の lookup / insert / evict / stats が会計を壊さない。
#[test]
fn lru_concurrent_lookup_insert_evict_keeps_accounting() {
    const SLOT: usize = 100;
    const CAP: usize = 64 * SLOT;
    let c: Arc<Mutex<VramLru<u16, u32>>> = Arc::new(Mutex::new(VramLru::new(CAP)));
    let mut hs = Vec::new();
    for t in 0..4u16 {
        let c = Arc::clone(&c);
        hs.push(std::thread::spawn(move || {
            let (mut hits, mut misses) = (0u64, 0u64);
            for i in 0..200u16 {
                // スレッドごとに別の鍵空間 (50 本) を回す。
                let k = t * 100 + (i % 50);
                let mut g = c.lock().expect("ロックが poisoned");
                if g.get_mut(&k).is_some() {
                    hits += 1;
                } else {
                    let ev = g.make_room_for(&k, SLOT).expect("余地");
                    assert!(ev.len() <= CAP / SLOT, "1 回で追い出しすぎた");
                    g.insert(k, SLOT, k as u32);
                    misses += 1;
                }
                assert!(g.used_bytes() <= g.cap_bytes(), "容量超過");
                assert_eq!(g.used_bytes(), g.len() * SLOT, "会計が本数と一致しない");
                assert!(g.len() <= CAP / SLOT);
            }
            (hits, misses)
        }));
    }
    let (mut hits, mut misses) = (0u64, 0u64);
    for h in hs {
        let (a, b) = h.join().expect("スレッドが panic した");
        hits += a;
        misses += b;
    }
    let g = c.lock().expect("ロック");
    assert_eq!(hits + misses, 800, "操作数が合わない");
    assert_eq!(g.stats().hits, hits, "ヒット数の会計が合わない");
    assert_eq!(g.stats().misses, misses, "ミス数の会計が合わない");
    assert_eq!(g.stats().evictions, misses.saturating_sub(64), "追い出し数");
    assert!(g.used_bytes() <= g.cap_bytes());
    assert_eq!(g.used_bytes(), g.len() * SLOT);
    assert_eq!(g.len(), 64, "最終常駐数");
}

// ---------------------------------------------------------------------------
// 6. 破損ファイル (使用回数 / 人気順)
// ---------------------------------------------------------------------------

/// 0 バイト・識別子違い・切り詰めは Err。読むだけでは `.tmp` を作らない。
#[test]
fn corrupt_zero_bad_magic_and_truncated_files_are_err() {
    let dir = TempDir::new("corrupt-basic");
    let stats = sample_counts();
    let full_stats = exp_stats::encode(&stats);
    let full_pop = pop_init::encode(&sample_profile());

    // 0 バイト。
    let zero_stats = dir.path().join("dnnoexps-zero.bin");
    let zero_pop = dir.path().join("pop-dnnoexps-zero.bin");
    std::fs::write(&zero_stats, b"").unwrap();
    std::fs::write(&zero_pop, b"").unwrap();
    assert!(exp_stats::load_file(&zero_stats, "modelA", 3_072_000, 0).is_err());
    assert!(pop_init::load(&zero_pop).is_err());

    // 識別子違い。
    let mut bad = full_stats.clone();
    bad[0] ^= 0xff;
    let p = dir.path().join("dnnoexps-badmagic.bin");
    std::fs::write(&p, &bad).unwrap();
    assert!(exp_stats::load_file(&p, "modelA", 3_072_000, 0).is_err());
    let mut bad = full_pop.clone();
    bad[0] ^= 0xff;
    let q = dir.path().join("pop-dnnoexps-badmagic.bin");
    std::fs::write(&q, &bad).unwrap();
    assert!(pop_init::load(&q).is_err());

    // 切り詰め (ヘッダ境界と本文の半ば)。
    for len in [
        1usize,
        8,
        23,
        24,
        full_stats.len() / 2,
        full_stats.len() - 1,
    ] {
        if len >= full_stats.len() {
            continue;
        }
        let p = dir.path().join(format!("dnnoexps-cut-{len}.bin"));
        std::fs::write(&p, &full_stats[..len]).unwrap();
        assert!(
            exp_stats::load_file(&p, "modelA", 3_072_000, 0).is_err(),
            "使用回数 {len} バイトが読めた"
        );
        let q = dir.path().join(format!("pop-dnnoexps-cut-{len}.bin"));
        std::fs::write(&q, &full_pop[..len.min(full_pop.len())]).unwrap();
        if len < full_pop.len() {
            assert!(pop_init::load(&q).is_err(), "人気順 {len} バイトが読めた");
        }
    }

    // 破損ファイルを読んでも一時ファイルは作られない。
    assert!(tmp_files(dir.path()).is_empty(), "読むだけで .tmp が残った");
}

/// 過大なヘッダ (巨大な層数・セル数) は安く Err になり、確保しない。
#[test]
fn corrupt_oversized_headers_are_rejected_cheaply() {
    // 使用回数: u32::MAX x u32::MAX。
    let mut b = Vec::new();
    b.extend_from_slice(&exp_stats::MAGIC);
    b.extend_from_slice(&exp_stats::FORMAT_VERSION.to_le_bytes());
    b.extend_from_slice(&u32::MAX.to_le_bytes());
    b.extend_from_slice(&u32::MAX.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    assert!(exp_stats::decode(&b).is_err(), "過大なセル数が通った");

    // 使用回数: dir_len がファイル長を超える。
    let mut b = Vec::new();
    b.extend_from_slice(&exp_stats::MAGIC);
    b.extend_from_slice(&exp_stats::FORMAT_VERSION.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(exp_stats::decode(&b).is_err(), "過大な dir_len が通った");

    // 人気順: 層数が u16 の範囲外。
    let mut b = Vec::new();
    b.extend_from_slice(pop_init::MAGIC);
    b.extend_from_slice(&pop_init::VERSION.to_le_bytes());
    b.extend_from_slice(&70_000u32.to_le_bytes());
    b.extend_from_slice(&512u32.to_le_bytes());
    assert!(pop_init::decode(&b).is_err(), "層数 70000 が通った");

    // 人気順: expert 数 0 / 範囲外の expert id / 本数 > expert 数。
    let mut b = Vec::new();
    b.extend_from_slice(pop_init::MAGIC);
    b.extend_from_slice(&pop_init::VERSION.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    assert!(pop_init::decode(&b).is_err(), "expert 数 0 が通った");

    let mut b = Vec::new();
    b.extend_from_slice(pop_init::MAGIC);
    b.extend_from_slice(&pop_init::VERSION.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&9u16.to_le_bytes()); // expert id 9 >= 4
    assert!(pop_init::decode(&b).is_err(), "範囲外 expert id が通った");

    let mut b = Vec::new();
    b.extend_from_slice(pop_init::MAGIC);
    b.extend_from_slice(&pop_init::VERSION.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&5u32.to_le_bytes()); // count > n_expert
    assert!(pop_init::decode(&b).is_err(), "本数 > expert 数が通った");
}

/// 非有限バイト列 (NaN / 0xFF) のファイルは panic せず Err、起動時は fallback。
#[test]
fn corrupt_nonfinite_bytes_fall_back_without_panic() {
    let dir = TempDir::new("corrupt-nonfinite");
    let patterns: Vec<Vec<u8>> = vec![
        vec![0x7f, 0xc0, 0x00, 0x00].repeat(64), // f32::NAN のビット列
        vec![0xff; 256],
        (0..256u16).map(|i| (i * 37) as u8).collect(),
    ];
    for (i, pat) in patterns.iter().enumerate() {
        let p = dir.path().join(format!("pop-dnnoexps-nf-{i}.bin"));
        let q = dir.path().join(format!("dnnoexps-nf-{i}.bin"));
        std::fs::write(&p, pat).unwrap();
        std::fs::write(&q, pat).unwrap();
        assert!(pop_init::load(&p).is_err(), "パターン {i}: 人気順が読めた");
        assert!(
            exp_stats::load_file(&q, "modelA", 3_072_000, 0).is_err(),
            "パターン {i}: 使用回数が読めた"
        );
    }
    // 壊れたサイドカーがあっても起動時の決定は panic しない:
    // 48x512 は同梱の表へ、形の合わないモデルは「何もしない」へ落ちる。
    let bad = dir.path().join("pop-bad.bin");
    std::fs::write(&bad, vec![0xff; 128]).unwrap();
    let mut note = Vec::new();
    let (p, src) = pop_init::startup_profile(Some(&bad), 48, 512, &mut note);
    assert_eq!(src, Source::Builtin, "同梱の表に落ちなかった: {note:?}");
    assert!(p.matches(48, 512));
    assert!(!note.is_empty(), "捨てた理由が残っていない");

    let mut note = Vec::new();
    let (p, src) = pop_init::startup_profile(Some(&bad), 4, 8, &mut note);
    assert_eq!(
        src,
        Source::None,
        "形違いで何もしないに落ちなかった: {note:?}"
    );
    assert!(p.is_empty());
    assert!(tmp_files(dir.path()).is_empty(), ".tmp が残った");
}

/// 保存失敗 (一時パスがディレクトリ) は Err で、対象も `.tmp` も残さない。
#[test]
fn failed_save_leaves_target_and_tmp_clean() {
    let dir = TempDir::new("save-fail");
    let stats_name = exp_stats::stats_file_name("modelA", 3_072_000);
    let stats_path = dir.path().join(&stats_name);
    let pop_path = pop_init::resolve_path(None, dir.path().to_str(), "modelA", 3_072_000);

    // 正常な保存は一時ファイルを残さない。
    exp_stats::save_atomic(&stats_path, &sample_counts()).expect("stats 保存");
    pop_init::save_atomic(&pop_path, &sample_profile()).expect("pop 保存");
    assert!(tmp_files(dir.path()).is_empty(), "成功時に .tmp が残った");

    // 一時ファイルの名前をディレクトリで塞ぐ → Err、対象は変わらない。
    let stats_tmp = dir
        .path()
        .join(format!("{stats_name}.tmp.{}", std::process::id()));
    std::fs::create_dir_all(&stats_tmp).unwrap();
    let mut changed = sample_counts();
    changed.cells[0] = 12345;
    assert!(
        exp_stats::save_atomic(&stats_path, &changed).is_err(),
        "tmp がディレクトリでも保存が成功した"
    );
    let got = exp_stats::load_file(&stats_path, "modelA", 3_072_000, changed.fingerprint)
        .expect("既存の対象は無傷");
    assert_eq!(got, sample_counts(), "失敗した保存で対象が壊れた");
    assert_eq!(
        std::fs::read_dir(&stats_tmp).unwrap().count(),
        0,
        "塞いだディレクトリの中に書きかけが残った"
    );
    std::fs::remove_dir_all(&stats_tmp).unwrap();

    let pop_tmp = dir.path().join(format!(
        "{}.tmp.{}",
        pop_path.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ));
    std::fs::create_dir_all(&pop_tmp).unwrap();
    assert!(
        pop_init::save_atomic(&pop_path, &Profile::uniform(3, 4)).is_err(),
        "tmp がディレクトリでも人気順の保存が成功した"
    );
    assert_eq!(
        pop_init::load(&pop_path).expect("既存の対象は無傷"),
        sample_profile()
    );
    std::fs::remove_dir_all(&pop_tmp).unwrap();

    // 後始末後、ディレクトリには 2 つの対象だけが残る。
    assert!(tmp_files(dir.path()).is_empty(), ".tmp が残った");
    assert_eq!(list_names(dir.path()).len(), 2, "余計なファイルが残った");
}

/// 保存先の親が無い場合も panic せず Err (使用回数) / 親を作って成功 (人気順)。
#[test]
fn missing_parent_is_err_or_created_without_panic() {
    let dir = TempDir::new("missing-parent");
    let missing = dir.path().join("no").join("such").join("dir");

    let stats = missing.join(exp_stats::stats_file_name("modelA", 3_072_000));
    assert!(
        exp_stats::save_atomic(&stats, &sample_counts()).is_err(),
        "親の無い使用回数保存が成功した"
    );
    assert!(!missing.exists(), "失敗した保存が親を作った");

    let pop = missing.join("pop-dnnoexps-modelA-3072000.bin");
    pop_init::save_atomic(&pop, &sample_profile()).expect("人気順は親を作る");
    assert_eq!(pop_init::load(&pop).expect("読める"), sample_profile());
    assert!(
        tmp_files(missing.parent().unwrap()).is_empty(),
        ".tmp が親に残った"
    );
}

// `DEFAULT_CHUNK_MB` は slab の既定チャンクをテストの前提として参照する。
#[test]
fn slab_default_chunk_holds_at_least_one_expert() {
    let chunk = chunk_bytes();
    assert_eq!(chunk, DEFAULT_CHUNK_MB << 20);
    // 典型的な expert 1 本 (3,072,000 B) より大きい (1 チャンクに複数本入る)。
    assert!(chunk > 3_072_000, "既定チャンクが expert 1 本以下");
    assert!(chunk / 3_072_000 >= 1);
}
