//! task 2386: `denno_engine::kv_snapshot` の安全性 (OOM / panic) 回帰テスト。
//!
//! P2022 が指摘した 4 本の攻撃・破損ベクタを、公開 API (`load` / `encode` /
//! `KvCache`) だけで再現する。どれも「プロセスを abort / panic させず
//! `SnapshotError` で拒否し、復元先キャッシュを触らない」ことを要求する。
//!
//! 1. 72 バイトのファイルに `n_layers = u32::MAX` → 旧実装は
//!    `Vec::with_capacity(4.29e9)` (~100 GB) で abort した。
//! 2. `n_tokens = 0` で KV 層を持つストリーム → 旧実装は `restore` の
//!    「空スナップショット層は GDN 層のみ」assert で panic した。
//! 3. GDN 層の tag に KV ビットを偽造 (`tag = 3`) → 旧実装は空の KV
//!    バッファへ copy して OOB panic した。
//! 4. GDN の `conv_len` を `1 << 62` に偽造 → `n * 4` が溢れる。現行は
//!    `checked_mul` で `Truncated` を返す (task 1627 の持ち込み分の番人)。
//!
//! CPU-only・合成した小さな次元のみ・外部ファイル不要。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{
    encode, load, prompt_hash, save, snapshot_path_for, SnapshotError, HEADER_LEN, MAGIC, VERSION,
};
use denno_engine::model::exp_stats::{FNV_OFFSET, FNV_PRIME};

// ===== 割り当て量の監視 =====
//
// 「拒否する前に巨大な確保をしない」ことを実バイト数で確かめる。
// このテストバイナリ内だけの集計アロケータを入れ、全テストを `serial()` で
// 直列化して他スレッドの割り当てを計測に混ぜない。

struct CountingAlloc;

static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn note_alloc(bytes: usize) {
    let now = CUR.fetch_add(bytes, Ordering::SeqCst) + bytes;
    PEAK.fetch_max(now, Ordering::SeqCst);
}

unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = std::alloc::System.alloc(layout);
        if !p.is_null() {
            note_alloc(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        CUR.fetch_sub(layout.size(), Ordering::SeqCst);
        std::alloc::System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, old: std::alloc::Layout, new_size: usize) -> *mut u8 {
        let p = std::alloc::System.realloc(ptr, old, new_size);
        if !p.is_null() {
            CUR.fetch_sub(old.size(), Ordering::SeqCst);
            note_alloc(new_size);
        }
        p
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

/// 計測区間の最大確保バイト数 (開始時点からの増分) を返す。
fn measure_peak_growth(f: impl FnOnce()) -> usize {
    let base = CUR.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    f();
    PEAK.swap(base, Ordering::SeqCst).saturating_sub(base)
}

/// テスト同士を直列化する (確保量の計測がプロセス全体で共有のため)。
fn serial() -> MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

// ===== 一時ディレクトリ =====

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "denno_kv_snap_safety_2386_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("一時ディレクトリを作れない");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_bytes(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, bytes).expect("テスト用バイト列を書けない");
    p
}

// ===== wire format ヘルパ =====

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn checksum(bytes: &[u8]) -> u64 {
    fnv(FNV_OFFSET, bytes)
}

fn push_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn push_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn push_f32s(v: &mut Vec<u8>, n: usize) {
    for i in 0..n {
        v.extend_from_slice(&(i as f32).to_le_bytes());
    }
}

/// 検証を通るヘッダ + 任意ペイロードのストリームを組み立てる。
#[allow(clippy::too_many_arguments)]
fn craft(
    n_tokens: u64,
    n_layers: u32,
    kv_dim: u32,
    gdn_layers: u32,
    fp: u64,
    prompt: &[u32],
    payload: &[u8],
) -> Vec<u8> {
    let mut b = Vec::with_capacity(HEADER_LEN + payload.len());
    b.extend_from_slice(&MAGIC);
    push_u32(&mut b, VERSION);
    push_u32(&mut b, HEADER_LEN as u32);
    push_u64(&mut b, fp);
    push_u64(&mut b, prompt_hash(prompt));
    push_u64(&mut b, n_tokens);
    push_u32(&mut b, n_layers);
    push_u32(&mut b, kv_dim);
    push_u32(&mut b, gdn_layers);
    push_u32(&mut b, 0);
    push_u64(&mut b, payload.len() as u64);
    push_u64(&mut b, checksum(payload));
    debug_assert_eq!(b.len(), HEADER_LEN);
    b.extend_from_slice(payload);
    b
}

/// 復元先がまったく触られていないこと (失敗時の不変条件)。
fn assert_cache_untouched(c: &KvCache, tag: &str) {
    assert_eq!(c.len(), 0, "{tag}: 失敗時に len が変わった");
    assert_eq!(c.capacity(), 0, "{tag}: 失敗時にバッファを確保した");
}

// ===== キャッシュ生成 =====

/// 4 層・kv_dim 3・層 1 だけ GDN スロット (conv 2 / ssm 3) を持つ。
fn mixed_cache() -> KvCache {
    let mut c = KvCache::new(4, 3, 16);
    c.attach_gdn_slot(1, 2, 3);
    c
}

fn fill(c: &mut KvCache, n: usize, salt: u32) {
    let dim = c.kv_dim();
    for layer in 0..c.n_layers() {
        if c.has_gdn_slot(layer) {
            continue;
        }
        let (k, v) = c.kv_bufs(layer, n);
        for i in 0..n * dim {
            k[i] = f32::from_bits(0x3f80_0000u32.wrapping_add(salt).wrapping_add(i as u32));
            v[i] = f32::from_bits(0x4000_0000u32.wrapping_add(salt).wrapping_add(i as u32));
        }
    }
    c.advance(n);
    for layer in 0..c.n_layers() {
        if let Some((conv, ssm)) = c.gdn_state_mut(layer) {
            for (i, x) in conv.iter_mut().enumerate() {
                *x = f32::from_bits(0x4040_0000u32.wrapping_add(i as u32));
            }
            for (i, x) in ssm.iter_mut().enumerate() {
                *x = f32::from_bits(0x4080_0000u32.wrapping_add(i as u32));
            }
        }
    }
}

// ===== テスト =====

/// ベクタ 1: `n_layers = u32::MAX` の 72 バイトファイルで ~100 GB を確保しない。
#[test]
fn huge_n_layers_is_rejected_without_giant_allocation() {
    let _g = serial();
    let dir = TempDir::new("huge_layers");
    let prompt: Vec<u32> = vec![1, 2, 3];
    let fp = 0x2386_0001u64;

    // ペイロード 0 バイト (72 バイトのファイル全体) + checksum は空列で正しい。
    let bytes = craft(prompt.len() as u64, u32::MAX, 3, 0, fp, &prompt, &[]);
    assert_eq!(bytes.len(), HEADER_LEN);
    let path = write_bytes(dir.path(), "huge_layers.kvsnap", &bytes);

    let mut dst = mixed_cache();
    let mut slot = None;
    let peak = measure_peak_growth(|| {
        slot = Some(load(&mut dst, &path, fp, &prompt));
    });
    let err = slot
        .expect("計測区間が実行されなかった")
        .expect_err("n_layers = u32::MAX を受け入れた");
    // ガードが発火したことを expected の値で固定する (別の検証で落ちた緑を排除)。
    // 期待値は ヘッダ + 4 バイト x 宣言層数。
    match err {
        SnapshotError::Truncated { expected, actual } => {
            assert_eq!(actual, HEADER_LEN, "actual は実ファイル長");
            assert_eq!(
                expected,
                HEADER_LEN + 4 * u32::MAX as usize,
                "層数ガード以外の Truncated"
            );
        }
        other => panic!("Truncated を期待: {other}"),
    }
    assert!(
        peak < 1024 * 1024,
        "拒否までに 1 MiB を超える確保 ({peak} バイト)"
    );
    assert_cache_untouched(&dst, "huge_layers");
}

/// ベクタ 2: `n_tokens = 0` で KV 層を持つストリームは panic せず拒否する。
#[test]
fn zero_tokens_with_kv_layer_is_rejected() {
    let _g = serial();
    let dir = TempDir::new("zero_tokens_kv");
    let prompt: Vec<u32> = Vec::new();
    let fp = 0x2386_0002u64;

    // n_tokens 0 なので KV 実体は 0 要素。tag = KV のみ。
    let mut payload = Vec::new();
    push_u32(&mut payload, 1);
    let bytes = craft(0, 1, 3, 0, fp, &prompt, &payload);
    let path = write_bytes(dir.path(), "zero_tokens_kv.kvsnap", &bytes);

    let mut dst = mixed_cache();
    let err = load(&mut dst, &path, fp, &prompt).expect_err("0-token + KV 層を受け入れた");
    match &err {
        SnapshotError::ShapeMismatch(msg) => assert!(
            msg.contains("n_tokens 0"),
            "0-token ガード以外の ShapeMismatch: {msg}"
        ),
        other => panic!("ShapeMismatch を期待: {other}"),
    }
    assert_cache_untouched(&dst, "zero_tokens_kv");
}

/// ベクタ 3: GDN 層の tag に KV ビットを偽造すると OOB copy で panic していた。
#[test]
fn forged_kv_bit_on_gdn_layer_is_rejected() {
    let _g = serial();
    let dir = TempDir::new("forged_tag");
    let prompt: Vec<u32> = vec![7, 8];
    let fp = 0x2386_0003u64;
    let n = prompt.len();
    let kv_dim = 3usize;

    // tag = 3 (KV + GDN)。KV と GDN の実体も一通り詰めて「形だけは正しい」列にする。
    let mut payload = Vec::new();
    push_u32(&mut payload, 3);
    push_f32s(&mut payload, 2 * n * kv_dim);
    push_u64(&mut payload, 2);
    push_f32s(&mut payload, 2);
    push_u64(&mut payload, 3);
    push_f32s(&mut payload, 3);
    let bytes = craft(n as u64, 1, kv_dim as u32, 1, fp, &prompt, &payload);
    let path = write_bytes(dir.path(), "forged_tag.kvsnap", &bytes);

    // GDN スロットを持つ 1 層キャッシュ (旧実装では KV 先が空で OOB panic)。
    let mut dst = KvCache::new(1, kv_dim, 16);
    dst.attach_gdn_slot(0, 2, 3);
    let err = load(&mut dst, &path, fp, &prompt).expect_err("KV+GDN 同時 tag を受け入れた");
    match &err {
        SnapshotError::ShapeMismatch(msg) => assert!(
            msg.contains("KV と GDN"),
            "tag ガード以外の ShapeMismatch: {msg}"
        ),
        other => panic!("ShapeMismatch を期待: {other}"),
    }
    assert_eq!(dst.len(), 0, "失敗時に len が変わった");
}

/// ベクタ 4: GDN の `conv_len` 偽造で `n * 4` を溢れさせない。
#[test]
fn forged_gdn_conv_len_does_not_overflow() {
    let _g = serial();
    let dir = TempDir::new("gdn_overflow");
    let prompt: Vec<u32> = vec![4, 5, 6];
    let fp = 0x2386_0004u64;

    let mut payload = Vec::new();
    push_u32(&mut payload, 2); // tag = GDN のみ
    push_u64(&mut payload, 1u64 << 62); // conv_len: * 4 が usize で溢れる
    let bytes = craft(prompt.len() as u64, 1, 3, 1, fp, &prompt, &payload);
    let path = write_bytes(dir.path(), "gdn_overflow.kvsnap", &bytes);

    let mut dst = KvCache::new(1, 3, 16);
    dst.attach_gdn_slot(0, 2, 3);
    let mut slot = None;
    let peak = measure_peak_growth(|| {
        slot = Some(load(&mut dst, &path, fp, &prompt));
    });
    let err = slot
        .expect("計測区間が実行されなかった")
        .expect_err("conv_len の溢れを受け入れた");
    assert!(
        matches!(err, SnapshotError::Truncated { .. }),
        "Truncated を期待: {err}"
    );
    assert!(
        peak < 1024 * 1024,
        "拒否までに 1 MiB を超える確保 ({peak} バイト)"
    );
    assert_eq!(dst.len(), 0, "失敗時に len が変わった");
}

/// 対照: ガード追加後も正規のスナップショットは往復できる (誤検知しない)。
#[test]
fn legitimate_snapshot_still_roundtrips() {
    let _g = serial();
    let dir = TempDir::new("legit");
    let prompt: Vec<u32> = vec![21, 22, 23];
    let fp = 0x2386_0005u64;

    let mut src = mixed_cache();
    fill(&mut src, prompt.len(), 0x11);
    let bytes = encode(&src, prompt.len(), fp, &prompt).expect("encode が失敗した");
    let path = save(&src, prompt.len(), dir.path(), fp, &prompt, 0).expect("save が失敗した");
    assert_eq!(path, snapshot_path_for(dir.path(), fp, &prompt));
    assert_eq!(fs::read(&path).unwrap(), bytes, "save と encode の不一致");

    let mut dst = mixed_cache();
    load(&mut dst, &path, fp, &prompt).expect("正規スナップショットを拒否した");
    assert_eq!(dst.len(), src.len());
    let (sk, sv) = src.snapshot(prompt.len());
    let (dk, dv) = dst.snapshot(prompt.len());
    assert_eq!(sk, dk, "KV K が往復しない");
    assert_eq!(sv, dv, "KV V が往復しない");
    assert_eq!(src.gdn_snapshot(), dst.gdn_snapshot(), "GDN が往復しない");
}
