//! task 2857: expert キャッシュの載せ替え方針 (LRU / TinyLFU) の監査。
//!
//! 対象は CPU 側の 2 か所:
//! - `model/cache_policy.rs` — 4 bit count-min sketch と env パーサ
//! - `model/expert_cache.rs` — スロット LRU と `slots_within_cap` の会計
//! - 併せて `model/expert_vram.rs` の `VramLru` (頻度ゲートの本体。GPU 無しで回る)
//!
//! 見るのは 4 つ:
//! 1. 容量 0 / 1 / 4 / 1024 で Zipf・逐次走査・作業集合の移動を流したときの
//!    **厳密な容量不変条件** (`live_bytes <= cap_bytes`)。
//! 2. 同じ鍵を二重に持たないこと (live 集合・追い出し順・`keys()` の重複 0)。
//! 3. ヒット / ミス / 追い出し / 頻度ゲート拒否 / 過大の**完全一致**。
//! 4. 統計のリセットと、全消しのあと 0 に戻ること (clear / reset)。
//!
//! 決定性: 乱数は固定種の xorshift64* だけ。`--test-threads=1` 前提。

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use denno_engine::model::cache_policy::{
    key_hash, policy_from_env, policy_from_value, CachePolicy, FreqSketch, EXPERT_CACHE_POLICY_ENV,
    SKETCH_MAX_COUNT,
};
use denno_engine::model::expert_cache::{
    slots_for_mb, slots_within_cap, CacheStats, ExpertCache, ExpertKey, PreadAt,
};
use denno_engine::model::expert_vram::{LruError, VramLru};

// ---------------------------------------------------------------------------
// 決定的な乱数とトレース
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
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Zipf(alpha) に従う鍵列 (小さい番号ほど出やすい)。
fn zipf_trace(n: usize, len: usize, alpha: f64, seed: u64) -> Vec<u16> {
    assert!(n > 0 && n <= u16::MAX as usize);
    let mut acc = 0.0f64;
    let mut cdf = Vec::with_capacity(n);
    for i in 1..=n {
        acc += 1.0 / (i as f64).powf(alpha);
        cdf.push(acc);
    }
    for v in cdf.iter_mut() {
        *v /= acc;
    }
    let mut rng = Rng::new(seed);
    (0..len)
        .map(|_| {
            let r = rng.unit();
            let i = cdf.partition_point(|&c| c < r);
            i.min(n - 1) as u16
        })
        .collect()
}

/// 0..span を繰り返す逐次走査 (キャッシュには最悪の並び)。
fn scan_trace(span: usize, len: usize) -> Vec<u16> {
    (0..len).map(|i| (i % span) as u16).collect()
}

/// 作業集合の移動: `period` アクセスごとに `win` 本の窓をずらす。
fn shift_trace(len: usize, win: usize, period: usize, seed: u64) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    (0..len)
        .map(|i| {
            let base = ((i / period) * win) as u16;
            base.wrapping_add((rng.next() % win as u64) as u16)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. env パーサ (cache_policy.rs)
// ---------------------------------------------------------------------------

#[test]
fn env_parser_handles_unknown_empty_and_mixed_case() {
    // 既定は TinyLfu。未設定・空・空白だけ・知らない値・近い綴りは全部こちら。
    for v in [
        None,
        Some(""),
        Some("   "),
        Some("\t\n"),
        Some("banana"),
        Some("lruu"),
    ] {
        assert_eq!(
            policy_from_value(v),
            CachePolicy::TinyLfu,
            "既定は TinyLfu: {v:?}"
        );
    }
    for v in [
        "tinylfu",
        "TinyLFU",
        "tInYlFu",
        "w-tinylfu",
        "wtinylfu",
        "tlfu",
        "1",
        "on",
        "true",
        "yes",
    ] {
        assert_eq!(policy_from_value(Some(v)), CachePolicy::TinyLfu, "{v:?}");
    }

    // 切り戻しは lru / 0 / off / false。大文字小文字と前後の空白は吸収する。
    for v in [
        "lru", "LRU", " Lru ", "lru\n", "\tlru\t", "lru ", "0", "off", "OFF", " false ", "False",
    ] {
        assert_eq!(policy_from_value(Some(v)), CachePolicy::Lru, "{v:?}");
    }

    // 非 ASCII・NUL 混じり・長い文字列でも panic しない (既定へ落ちる)。
    let long = "x".repeat(4096);
    for v in ["ｌｒｕ", "Ω", "lru\u{0}", "lru\u{3000}", long.as_str()] {
        let got = policy_from_value(Some(v));
        assert!(
            got == CachePolicy::TinyLfu || got == CachePolicy::Lru,
            "想定外の値: {v:?} -> {got:?}"
        );
    }
    // 全角の lru は lru ではない (ASCII だけを畳む)。
    assert_eq!(policy_from_value(Some("ｌｒｕ")), CachePolicy::TinyLfu);
}

#[test]
fn env_parser_reads_process_variable() {
    let prev = std::env::var(EXPERT_CACHE_POLICY_ENV).ok();
    std::env::set_var(EXPERT_CACHE_POLICY_ENV, " LRU ");
    assert_eq!(policy_from_env(), CachePolicy::Lru, "空白つき大文字");
    std::env::set_var(EXPERT_CACHE_POLICY_ENV, "WeIrD");
    assert_eq!(policy_from_env(), CachePolicy::TinyLfu, "知らない値は既定");
    std::env::set_var(EXPERT_CACHE_POLICY_ENV, "");
    assert_eq!(policy_from_env(), CachePolicy::TinyLfu, "空は既定");
    std::env::remove_var(EXPERT_CACHE_POLICY_ENV);
    assert_eq!(policy_from_env(), CachePolicy::TinyLfu, "未設定は既定");
    if let Some(v) = prev {
        std::env::set_var(EXPERT_CACHE_POLICY_ENV, v);
    }
}

// ---------------------------------------------------------------------------
// 2. FreqSketch (cache_policy.rs)
// ---------------------------------------------------------------------------

#[test]
fn sketch_clamps_sizes_and_ages_at_sample_size() {
    // width は 2 の冪へ切り上げ・最低 64、depth は 1..=4。
    let s = FreqSketch::new(0, 0);
    assert_eq!((s.width(), s.depth(), s.bytes()), (64, 1, 32));
    let s = FreqSketch::new(100, 9);
    assert_eq!((s.width(), s.depth(), s.bytes()), (128, 4, 256));

    // 加算は 15 で飽和する。
    let mut s = FreqSketch::new(64, 4); // sample_size = 640
    let h = key_hash(&(1u16, 2u16));
    for _ in 0..40 {
        s.record(h);
    }
    assert_eq!(s.estimate(h), SKETCH_MAX_COUNT, "15 で飽和");
    assert_eq!(s.halvings(), 0);
    // 640 回目で 1 回だけ半減する (最後の加算の直後。加算カウンタも半分に戻る)。
    for i in 0..600u64 {
        s.record(key_hash(&i));
    }
    assert_eq!(s.halvings(), 1, "sample_size で 1 回だけ半減");
    assert_eq!(s.additions(), 640 / 2, "半減で加算カウンタも半分に戻る");
    assert!(
        s.estimate(h) <= SKETCH_MAX_COUNT / 2 + 1,
        "半減後 {}",
        s.estimate(h)
    );
}

// ---------------------------------------------------------------------------
// 3. VramLru: 容量 0 / 1 / 4 / 1024 の不変条件と完全一致の会計
// ---------------------------------------------------------------------------

/// 1 本 = 100 バイト。容量はスロット数で数える。
const PER: usize = 100;

#[derive(Default, Debug, PartialEq, Eq)]
struct Summary {
    accesses: u64,
    hits: u64,
    inserts: u64,
    rejects: u64,
    too_big: u64,
    evictions: u64,
}

/// `VramLru` を実際の経路 (`get_mut` → `make_room_for` → `insert`) で回し、
/// **毎アクセス**不変条件と会計を確かめる。最後に全消しして 0 へ戻ることも見る。
fn drive_vram(policy: CachePolicy, cap_slots: usize, trace: &[u16], label: &str) -> Summary {
    let mut c: VramLru<u16, ()> = VramLru::with_policy(cap_slots * PER, policy);
    let mut live: HashSet<u16> = HashSet::new();
    let mut s = Summary::default();

    for (step, &k) in trace.iter().enumerate() {
        s.accesses += 1;
        if c.get_mut(&k).is_some() {
            assert!(
                live.contains(&k),
                "{label} step {step}: ヒットしたが live に無い"
            );
            s.hits += 1;
        } else {
            assert!(
                !live.contains(&k),
                "{label} step {step}: live の鍵をミス扱いした"
            );
            match c.make_room_for(&k, PER) {
                Ok(ev) => {
                    for (vk, _) in &ev {
                        assert!(
                            live.remove(vk),
                            "{label} step {step}: 追い出した {vk} が live に無い"
                        );
                    }
                    s.evictions += ev.len() as u64;
                    c.insert(k, PER, ());
                    assert!(live.insert(k), "{label} step {step}: 同じ鍵を二重に載せた");
                    s.inserts += 1;
                }
                Err(LruError::Rejected {
                    key_freq,
                    victim_freq,
                }) => {
                    assert_eq!(
                        policy,
                        CachePolicy::TinyLfu,
                        "{label} step {step}: lru が頻度ゲートで断った"
                    );
                    assert!(
                        key_freq < victim_freq,
                        "{label} step {step}: 拒否の向きが逆 ({key_freq} >= {victim_freq})"
                    );
                    s.rejects += 1;
                }
                Err(LruError::TooBig { bytes, cap }) => {
                    assert_eq!(
                        (bytes, cap),
                        (PER, cap_slots * PER),
                        "{label} step {step}: TooBig の値"
                    );
                    s.too_big += 1;
                }
            }
        }

        // --- 厳密な容量不変条件 ---
        let used = c.used_bytes();
        assert!(
            used <= c.cap_bytes(),
            "{label} step {step}: live {used} > cap {}",
            c.cap_bytes()
        );
        assert!(
            c.total_bytes() <= c.cap_bytes(),
            "{label} step {step}: used+pinned {} > cap {}",
            c.total_bytes(),
            c.cap_bytes()
        );
        // 会計 = 実体 (全エントリが 100 バイト)。
        assert_eq!(
            used,
            PER * live.len(),
            "{label} step {step}: used_bytes が実体と違う"
        );
        assert_eq!(c.len(), live.len(), "{label} step {step}: len が実体と違う");
        assert!(
            c.len() <= cap_slots,
            "{label} step {step}: 本数が容量を超えた"
        );

        // --- 完全一致の会計 ---
        let st = c.stats();
        assert_eq!(st.hits, s.hits, "{label} step {step}: hits");
        assert_eq!(st.misses, s.inserts, "{label} step {step}: misses");
        assert_eq!(st.evictions, s.evictions, "{label} step {step}: evictions");
        assert_eq!(
            st.admission_rejects, s.rejects,
            "{label} step {step}: admission_rejects"
        );
        assert_eq!(st.oversize, s.too_big, "{label} step {step}: oversize");
        assert_eq!(
            s.hits + s.inserts + s.rejects + s.too_big,
            s.accesses,
            "{label} step {step}: 全アクセスがどれかに数えられていない"
        );
        if policy == CachePolicy::Lru {
            assert_eq!(s.rejects, 0, "{label} step {step}: lru なのに拒否が出た");
        }

        // 追い出し順に重複が無いこと (ソートは重いので時々)。
        if step % 257 == 0 {
            let order = c.eviction_order();
            assert_eq!(
                order.len(),
                c.len(),
                "{label} step {step}: 追い出し順の本数"
            );
            let uniq: HashSet<u16> = order.iter().copied().collect();
            assert_eq!(
                uniq.len(),
                order.len(),
                "{label} step {step}: 追い出し順に重複"
            );
        }
    }

    // --- clean clear: 1 本ずつ外すと 0 に戻り、統計は動かない ---
    let keys = c.lru_keys();
    assert_eq!(keys.len(), c.len());
    let mut uniq = HashSet::new();
    for k in &keys {
        assert!(uniq.insert(*k), "{label}: lru_keys に重複");
    }
    for k in keys {
        assert!(c.remove(&k).is_some(), "{label}: remove が None を返した");
    }
    assert_eq!(c.used_bytes(), 0, "{label}: 全消し後も live が残る");
    assert_eq!(c.len(), 0, "{label}: 全消し後も本数が残る");
    assert_eq!(c.total_bytes(), 0);
    assert!(c.eviction_order().is_empty());
    let st = c.stats();
    assert_eq!(st.hits, s.hits, "{label}: remove で hits が動いた");
    assert_eq!(st.misses, s.inserts, "{label}: remove で misses が動いた");
    assert_eq!(
        st.evictions, s.evictions,
        "{label}: remove で evictions が動いた"
    );

    // 空から載せ直せる。
    if cap_slots > 0 {
        assert!(c.make_room_for(&0, PER).is_ok());
        c.insert(0, PER, ());
        assert_eq!(c.used_bytes(), PER);
        assert_eq!(c.len(), 1);
    }
    s
}

#[test]
fn vram_capacity_zero_holds_nothing() {
    for policy in [CachePolicy::Lru, CachePolicy::TinyLfu] {
        let trace = zipf_trace(64, 500, 1.1, 0x0c0f_fee1);
        let s = drive_vram(policy, 0, &trace, "cap0");
        assert_eq!(s.inserts, 0, "{policy:?}: 容量 0 で載った");
        assert_eq!(s.hits, 0, "{policy:?}: 容量 0 でヒットした");
        assert_eq!(s.evictions, 0);
        assert_eq!(
            s.rejects, 0,
            "{policy:?}: 容量 0 は TooBig であって拒否ではない"
        );
        assert_eq!(
            s.too_big, s.accesses,
            "{policy:?}: 全アクセスが TooBig でない"
        );
    }
}

#[test]
fn vram_capacity_one_holds_exactly_one() {
    for policy in [CachePolicy::Lru, CachePolicy::TinyLfu] {
        let trace = shift_trace(2000, 8, 64, 0x1111_2222);
        let s = drive_vram(policy, 1, &trace, "cap1");
        assert!(s.inserts > 0);
        assert!(s.evictions > 0, "{policy:?}: 容量 1 なのに追い出しが無い");
        assert!(s.hits > 0, "{policy:?}: 容量 1 で 1 回もヒットしない");
    }

    // LRU は「最後に触った 1 本」だけが残る (順序の意味まで確かめる)。
    let mut c: VramLru<u16, ()> = VramLru::new(PER);
    for k in 0..5u16 {
        c.make_room_for(&k, PER).expect("room");
        c.insert(k, PER, ());
    }
    assert_eq!(c.len(), 1);
    assert_eq!(c.lru_keys(), vec![4], "最新の 1 本だけ残る");
    assert_eq!(c.used_bytes(), PER);
    assert_eq!(c.stats().evictions, 4);
}

#[test]
fn vram_zipf_invariants_at_small_and_large_capacity() {
    let trace = zipf_trace(256, 3000, 1.1, 0x5eed_5eed);
    let small = drive_vram(CachePolicy::Lru, 4, &trace, "zipf-lru-4");
    let small_t = drive_vram(CachePolicy::TinyLfu, 4, &trace, "zipf-tiny-4");
    assert!(small.evictions > 0);
    assert!(
        small_t.rejects > 0,
        "頻度ゲートが 1 回も発火していない (分岐の証拠が無い)"
    );
    assert_eq!(
        small_t.accesses,
        small_t.hits + small_t.inserts + small_t.rejects + small_t.too_big
    );

    // 1024 スロット > 256 鍵なので、温まったあとは 1 本も追い出さない。
    let distinct: HashSet<u16> = trace.iter().copied().collect();
    let large = drive_vram(CachePolicy::TinyLfu, 1024, &trace, "zipf-tiny-1024");
    assert_eq!(large.evictions, 0, "容量が足りているのに追い出した");
    assert_eq!(large.rejects, 0, "追い出しが無いのに拒否した");
    assert_eq!(large.inserts, distinct.len() as u64, "異なり鍵の数だけ載る");
    assert_eq!(large.hits, 3000 - distinct.len() as u64);
}

#[test]
fn vram_sequential_scan_and_working_set_shift() {
    // 逐次走査: 容量 4 では全ミス (温まる前に次へ行く)。容量 1024 は全部載る。
    let scan = scan_trace(512, 2048);
    let s4 = drive_vram(CachePolicy::Lru, 4, &scan, "scan-lru-4");
    assert_eq!(s4.hits, 0, "逐次走査 512 鍵 × 容量 4 でヒットした");
    assert_eq!(s4.inserts, 2048);
    assert_eq!(s4.evictions, 2048 - 4);
    let s1024 = drive_vram(CachePolicy::Lru, 1024, &scan, "scan-lru-1024");
    assert_eq!(s1024.evictions, 0, "512 鍵は 1024 スロットに全部載る");
    assert_eq!(s1024.inserts, 512);
    assert_eq!(s1024.hits, 2048 - 512);

    // 作業集合の移動: 小容量では移動のたびにミスが出るが、不変条件は保たれる。
    let shift = shift_trace(3000, 32, 128, 0x3333_4444);
    let lru = drive_vram(CachePolicy::Lru, 4, &shift, "shift-lru-4");
    let tiny = drive_vram(CachePolicy::TinyLfu, 4, &shift, "shift-tiny-4");
    assert!(lru.evictions > 0 && tiny.evictions > 0);
    assert!(
        tiny.rejects > 0,
        "作業集合の移動で頻度ゲートが発火していない (分岐の証拠が無い)"
    );
    // 大きい容量なら移動しても入る (32 本の窓 + ずれても 1024 未満)。
    let big = drive_vram(CachePolicy::TinyLfu, 1024, &shift, "shift-tiny-1024");
    assert_eq!(big.evictions, 0);
}

#[test]
fn vram_capacity_math_never_exceeds_the_budget() {
    let sb = [1_000usize, 2_000, 3_000];
    let slots = [7usize, 5, 3];
    for cap in [
        0u64,
        1,
        999,
        1_000,
        5_999,
        6_000,
        6_001,
        26_000,
        60_000,
        u64::MAX,
    ] {
        let out = slots_within_cap(slots, sb, cap);
        let total: u128 = (0..3).map(|i| out[i] as u128 * sb[i] as u128).sum();
        assert!(total <= cap as u128, "cap={cap}: {total} が予算を超えた");
        assert!(
            out.iter().zip(slots.iter()).all(|(o, s)| o <= s),
            "cap={cap}: スロットを増やした"
        );
        if cap == 0 {
            assert_eq!(out, [0, 0, 0], "cap=0 は全部 0");
        }
    }
    assert_eq!(
        slots_within_cap(slots, sb, u64::MAX),
        slots,
        "予算内ならそのまま"
    );

    // MB → スロット数の下限は 1 (mb==0 は呼び出し側が弾く前提)。
    assert_eq!(slots_for_mb(1, 1 << 20), 1);
    assert_eq!(slots_for_mb(4, 1 << 20), 4);
    assert_eq!(slots_for_mb(1, 0), 1, "slot_bytes 0 は 1 へ寄せる");
}

// ---------------------------------------------------------------------------
// 4. ExpertCache: 容量 0 / 1 / 4 / 1024 の不変条件と会計
// ---------------------------------------------------------------------------

struct Mem {
    data: Vec<u8>,
    reads: AtomicU64,
}

impl Mem {
    fn new(data: Vec<u8>) -> Self {
        Mem {
            data,
            reads: AtomicU64::new(0),
        }
    }
    fn reads(&self) -> u64 {
        self.reads.load(Ordering::Relaxed)
    }
}

impl PreadAt for Mem {
    fn pread_at(&self, off: u64, buf: &mut [u8]) -> anyhow::Result<usize> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        let off = off as usize;
        if off >= self.data.len() {
            return Ok(0); // EOF
        }
        let n = buf.len().min(self.data.len() - off);
        buf[..n].copy_from_slice(&self.data[off..off + n]);
        Ok(n)
    }
}

const SLOT_BYTES: usize = 1024;

/// 鍵ごとに長さを変える (512 / 1024)。1 スロットを超えない範囲で混合量子化を模す。
fn len_of(k: u16) -> usize {
    if k % 2 == 0 {
        512
    } else {
        SLOT_BYTES
    }
}

fn key_of(k: u16) -> ExpertKey {
    ExpertKey {
        layer: k / 256,
        expert: k % 256,
    }
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i.wrapping_mul(31).wrapping_add(7)) as u8)
        .collect()
}

fn off_of(k: u16, data_len: usize) -> u64 {
    ((k as usize) * SLOT_BYTES % (data_len - SLOT_BYTES)) as u64
}

#[derive(Default, Debug, PartialEq, Eq)]
struct ESummary {
    accesses: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    bytes_read: u64,
}

fn drive_expert_cache(slots: usize, trace: &[u16], label: &str) -> ESummary {
    let data = pattern(2 << 20);
    let src = Mem::new(data.clone());
    let c = ExpertCache::new(slots, SLOT_BYTES);
    assert_eq!(c.slots(), slots);
    assert_eq!(c.slot_bytes(), SLOT_BYTES);
    let mut s = ESummary::default();

    for (step, &k) in trace.iter().enumerate() {
        s.accesses += 1;
        let key = key_of(k);
        let len = len_of(k);
        let off = off_of(k, data.len());
        let was_live = c.keys().contains(&key);
        let before_len = c.used();

        let got = c
            .get(key, off, len, &src)
            .unwrap_or_else(|e| panic!("{label} step {step}: get が失敗: {e}"));
        assert_eq!(
            &got[..],
            &data[off as usize..off as usize + len],
            "{label} step {step}: 返ったバイトが違う"
        );

        // --- 重複キー 0 と会計 = 実体 ---
        let after = c.keys();
        let uniq: HashSet<ExpertKey> = after.iter().copied().collect();
        assert_eq!(uniq.len(), after.len(), "{label} step {step}: 重複キー");
        assert_eq!(
            c.used(),
            uniq.len(),
            "{label} step {step}: used が keys と違う"
        );
        assert!(
            uniq.len() <= slots,
            "{label} step {step}: 本数が容量を超えた"
        );
        let sum: u64 = after.iter().map(|k| len_of(k.expert) as u64).sum();
        assert_eq!(
            c.used_bytes(),
            sum,
            "{label} step {step}: used_bytes が実体と違う"
        );

        // --- 厳密な容量不変条件 ---
        let cap_bytes = slots as u64 * SLOT_BYTES as u64;
        assert!(
            c.used_bytes() <= cap_bytes,
            "{label} step {step}: live {} > cap {cap_bytes}",
            c.used_bytes()
        );

        // --- 完全一致の会計 ---
        if was_live {
            s.hits += 1;
            assert_eq!(
                c.used(),
                before_len,
                "{label} step {step}: ヒットで本数が動いた"
            );
        } else {
            s.misses += 1;
            s.bytes_read += len as u64;
            if slots > 0 && before_len == slots {
                s.evictions += 1;
            }
            if slots == 0 {
                assert_eq!(c.used(), 0, "{label} step {step}: 容量 0 なのに載った");
            }
        }
        let st = c.stats();
        assert_eq!(st.hits, s.hits, "{label} step {step}: hits");
        assert_eq!(st.misses, s.misses, "{label} step {step}: misses");
        assert_eq!(st.evictions, s.evictions, "{label} step {step}: evictions");
        assert_eq!(
            st.bytes_read, s.bytes_read,
            "{label} step {step}: bytes_read"
        );
        assert_eq!(
            src.reads(),
            s.misses,
            "{label} step {step}: pread 回数がミス数と違う"
        );
        assert_eq!(s.hits + s.misses, s.accesses);
    }

    // --- reset_stats: 統計だけ 0、中身は温かいまま ---
    let mut c = c;
    let keys_before: Vec<ExpertKey> = c.keys();
    let used_before = c.used_bytes();
    c.reset_stats();
    assert_eq!(
        c.stats(),
        CacheStats::default(),
        "{label}: reset_stats が 0 にしない"
    );
    assert_eq!(
        c.keys().len(),
        keys_before.len(),
        "{label}: reset で中身が消えた"
    );
    assert_eq!(c.used_bytes(), used_before, "{label}: reset で常駐が動いた");

    // --- clean clear: evict で全部落とす ---
    for k in c.keys() {
        assert!(c.evict(k), "{label}: evict が false を返した");
    }
    assert_eq!(c.used(), 0, "{label}: 全消し後も本数が残る");
    assert_eq!(c.used_bytes(), 0, "{label}: 全消し後も live が残る");
    assert!(c.keys().is_empty());
    assert_eq!(
        c.stats(),
        CacheStats::default(),
        "{label}: evict が統計を動かした"
    );
    assert!(!c.evict(key_of(0)), "{label}: 空の evict が true");

    // 空から載せ直せる (容量 0 は毎回読むだけ)。
    let got = c.get(key_of(0), 0, 512, &src).expect("refill");
    assert_eq!(&got[..], &data[0..512]);
    if slots > 0 {
        assert_eq!(c.used(), 1, "{label}: 空から 1 本載らない");
        assert_eq!(c.used_bytes(), 512);
        assert_eq!(c.stats().misses, 1);
    } else {
        assert_eq!(c.used(), 0);
        assert_eq!(c.stats().misses, 1);
        assert_eq!(c.stats().bytes_read, 512);
    }
    s
}

#[test]
fn expert_cache_capacity_zero_never_caches() {
    let trace = zipf_trace(64, 400, 1.1, 0xabcd_0001);
    let s = drive_expert_cache(0, &trace, "ecache-0");
    assert_eq!(s.hits, 0, "容量 0 でヒットした");
    assert_eq!(s.misses, 400);
    assert_eq!(s.evictions, 0);
    let total: u64 = trace.iter().map(|&k| len_of(k) as u64).sum();
    assert_eq!(s.bytes_read, total);
}

#[test]
fn expert_cache_capacity_one_holds_exactly_one() {
    let trace = scan_trace(16, 200);
    let s = drive_expert_cache(1, &trace, "ecache-1");
    assert_eq!(s.hits, 0, "16 鍵の走査 × 1 スロットでヒットした");
    assert_eq!(s.evictions, 200 - 1, "2 本目から毎回追い出す");
}

#[test]
fn expert_cache_invariants_small_and_large() {
    for (slots, label) in [(4usize, "ecache-4"), (1024, "ecache-1024")] {
        let zipf = zipf_trace(256, 1500, 1.1, 0xfeed_0000 + slots as u64);
        let s = drive_expert_cache(slots, &zipf, label);
        assert!(s.inserts_like() > 0, "{label}: 1 本も載っていない");
        assert!(s.hits > 0, "{label}: ヒットが 1 回も無い");

        let scan = scan_trace(300, 900);
        let s = drive_expert_cache(slots, &scan, &format!("{label}-scan"));
        if slots == 1024 {
            assert_eq!(s.evictions, 0, "{label}: 300 鍵は 1024 スロットに載る");
            assert_eq!(s.misses, 300);
        } else {
            assert_eq!(s.evictions, s.misses - slots as u64);
        }

        let shift = shift_trace(1200, 24, 96, 0x9999_0000 + slots as u64);
        drive_expert_cache(slots, &shift, &format!("{label}-shift"));
    }
}

impl ESummary {
    /// 実際に載った本数 (ミス - 追い出し - 容量 0 の読み捨て)。
    fn inserts_like(&self) -> u64 {
        self.misses.saturating_sub(self.evictions)
    }
}

#[test]
fn expert_cache_zero_slots_counts_a_failed_read_as_a_miss() {
    // slots==0 の経路だけ、読みの失敗をミスに数えていなかった (slots>0 と不一致)。
    let src = Mem::new(vec![0u8; 64]);
    let c = ExpertCache::new(0, SLOT_BYTES);
    let k = ExpertKey {
        layer: 1,
        expert: 1,
    };
    assert!(c.get(k, 1024, 64, &src).is_err(), "EOF はエラー");
    let s = c.stats();
    assert_eq!(s.hits, 0);
    assert_eq!(s.misses, 1, "失敗した読みもミスに数える (slots>0 と同じ)");
    assert_eq!(s.bytes_read, 0, "失敗した読みを bytes_read に計上した");
    // 正常な読みはミス + バイト数。
    assert!(c.get(k, 0, 64, &src).is_ok());
    let s = c.stats();
    assert_eq!(s.misses, 2);
    assert_eq!(s.bytes_read, 64);
}

#[test]
fn expert_cache_rejects_len_over_slot_bytes_at_every_capacity() {
    let src = Mem::new(pattern(4096));
    let k = ExpertKey {
        layer: 0,
        expert: 3,
    };
    for slots in [0usize, 1, 4, 1024] {
        let c = ExpertCache::new(slots, SLOT_BYTES);
        let err = c.get(k, 0, SLOT_BYTES + 1, &src).unwrap_err().to_string();
        assert!(err.contains("超える"), "slots={slots}: {err}");
        assert_eq!(
            c.stats(),
            CacheStats::default(),
            "slots={slots}: 引数エラーをミスに数えた"
        );
        // 0 バイトも引数エラー (静かに 0 を返さない)。
        assert!(
            c.get(k, 0, 0, &src).is_err(),
            "slots={slots}: len=0 が通った"
        );
    }
}
