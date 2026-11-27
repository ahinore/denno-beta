//! task 2224: `denno_engine::kv_snapshot` の 0-token / 多層 / 破損ヘッダ境界テスト。
//!
//! 公開 API (`encode` / `save` / `load` / 定数 / `KvCache`) だけを使う。
//!
//! - 0-token: エンコーダは `n_tokens == 0` を `ShapeMismatch` で拒否する契約。
//!   保存も何も書かない。0-token のストリームは GDN のみの 1 層キャッシュに
//!   限り `load` できる (KV 層は空スナップショットを復元できない)。
//! - 多層: 6 層 (GDN 2 層 + KV 4 層) の往復が NaN / -0.0 を含めてビット一致する。
//! - 空 / 短い / magic 不正 / version 不正のバイト列を `Err` で拒否し、
//!   復元先キャッシュを書き換えない。
//! - 壊れた長さフィールド (payload_len / n_tokens / n_layers / GDN 長) で
//!   パニックせず、1 MiB を超える確保をしない。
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
// 「壊れた長さフィールドで巨大な確保をしない」ことを実バイト数で確かめる。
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
            "denno_kv_snap_edge_2224_{tag}_{}_{}",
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

    fn entry_count(&self) -> usize {
        fs::read_dir(&self.0)
            .expect("一時ディレクトリを読めない")
            .count()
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

fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn get_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// ヘッダの checksum フィールドを現在のペイロードに合わせ直す
/// (checksum より後段の検証を狙う破損ケース用)。
fn recompute_checksum(b: &mut [u8]) {
    let sum = checksum(&b[HEADER_LEN..]);
    put_u64(b, 64, sum);
}

fn push_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn push_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// 検証済みヘッダ + 任意ペイロードのストリームを組み立てる (encode を通さない)。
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

// ===== キャッシュ生成 =====

/// 3 層・kv_dim 2・GDN スロット無し。
fn kv_only_cache() -> KvCache {
    KvCache::new(3, 2, 16)
}

/// 6 層・kv_dim 4。層 0 と 4 だけ GDN スロットを持つ (GDN は KV を持たない)。
fn multi_layer_cache() -> KvCache {
    let mut c = KvCache::new(6, 4, 16);
    c.attach_gdn_slot(0, 2, 3);
    c.attach_gdn_slot(4, 2, 3);
    c
}

/// 1 層・GDN スロットのみ (長さ 0) のキャッシュ。
fn gdn_only_zero_cache() -> KvCache {
    let mut c = KvCache::new(1, 2, 8);
    c.attach_gdn_slot(0, 0, 0);
    c
}

/// ビット列をそのまま f32 として入れる (NaN / -0.0 / inf も往復対象)。
fn fill(c: &mut KvCache, n: usize, salt: u32) {
    let dim = c.kv_dim();
    for layer in 0..c.n_layers() {
        if c.has_gdn_slot(layer) {
            continue;
        }
        let (k, v) = c.kv_bufs(layer, n);
        for i in 0..n * dim {
            k[i] = f32::from_bits(
                0x3f80_0000u32
                    .wrapping_add(salt)
                    .wrapping_add((layer as u32) << 12)
                    .wrapping_add((i as u32).wrapping_mul(0x1f)),
            );
            v[i] = f32::from_bits(match i % 5 {
                0 => 0x8000_0000, // -0.0
                1 => 0x7fc0_0001, // NaN
                2 => 0x0000_0001, // 非正規化数
                3 => 0xbf80_0000, // -1.0
                _ => 0x7f80_0000, // +inf
            });
        }
    }
    c.advance(n);
    for layer in 0..c.n_layers() {
        if let Some((conv, ssm)) = c.gdn_state_mut(layer) {
            for (i, x) in conv.iter_mut().enumerate() {
                *x = f32::from_bits(0x7fc0_0000u32.wrapping_add(salt).wrapping_add(i as u32));
            }
            for (i, x) in ssm.iter_mut().enumerate() {
                *x = f32::from_bits(
                    0x3f00_0000u32
                        .wrapping_add(salt)
                        .wrapping_add((i as u32).wrapping_mul(3)),
                );
            }
        }
    }
}

fn cache_bits(c: &KvCache, n: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let (k, v) = c.snapshot(n);
    (
        k.iter()
            .map(|l| l.iter().map(|x| x.to_bits()).collect())
            .collect(),
        v.iter()
            .map(|l| l.iter().map(|x| x.to_bits()).collect())
            .collect(),
    )
}

fn gdn_bits(c: &KvCache) -> Vec<Option<(Vec<u32>, Vec<u32>)>> {
    c.gdn_snapshot()
        .iter()
        .map(|o| {
            o.as_ref().map(|(a, b)| {
                (
                    a.iter().map(|x| x.to_bits()).collect(),
                    b.iter().map(|x| x.to_bits()).collect(),
                )
            })
        })
        .collect()
}

/// エンコーダ仕様どおりのペイロード長 (層タグ + KV + GDN スロット)。
fn expected_payload_len(c: &KvCache, n: usize) -> usize {
    (0..c.n_layers())
        .map(|layer| {
            let mut len = 4;
            if !c.has_gdn_slot(layer) {
                len += 2 * n * c.kv_dim() * 4;
            }
            if let Some((conv_len, ssm_len)) = c.gdn_slot_len(layer) {
                len += 8 + conv_len * 4 + 8 + ssm_len * 4;
            }
            len
        })
        .sum()
}

/// 復元先がまったく触られていないこと (失敗時の不変条件)。
fn assert_cache_untouched(c: &KvCache, tag: &str) {
    assert_eq!(c.len(), 0, "{tag}: 失敗時に len が変わった");
    assert_eq!(c.capacity(), 0, "{tag}: 失敗時にバッファを確保した");
}

// ===== テスト =====

#[test]
fn zero_token_snapshot_is_rejected_by_encode_and_save() {
    let _g = serial();
    let dir = TempDir::new("zero_token");
    let mut src = kv_only_cache();
    fill(&mut src, 2, 0x10);
    let fp = 0x2224_0001u64;

    // n_tokens = 0 はエンコーダの契約違反 (プロンプト境界が無い)。
    match encode(&src, 0, fp, &[]) {
        Err(SnapshotError::ShapeMismatch(msg)) => {
            assert!(msg.contains("n_tokens"), "メッセージ: {msg}");
        }
        other => panic!("n_tokens=0 の encode は ShapeMismatch を期待: {other:?}"),
    }

    // 空でないプロンプトでも n_tokens が 0 なら同じく拒否。
    assert!(matches!(
        encode(&src, 0, fp, &[1, 2, 3]),
        Err(SnapshotError::ShapeMismatch(_))
    ));

    // save も何も書かない (ディレクトリは空のまま)。
    match save(&src, 0, dir.path(), fp, &[], 0) {
        Err(SnapshotError::ShapeMismatch(msg)) => {
            assert!(msg.contains("n_tokens"), "メッセージ: {msg}");
        }
        other => panic!("n_tokens=0 の save は ShapeMismatch を期待: {other:?}"),
    }
    assert_eq!(dir.entry_count(), 0, "0-token の save がファイルを残した");

    // 元キャッシュは不変。
    assert_eq!(src.len(), 2);
    assert_eq!(src.capacity(), 2);
}

#[test]
fn zero_token_gdn_only_stream_loads_without_allocating_kv() {
    let _g = serial();
    let dir = TempDir::new("zero_token_gdn");
    let fp = 0x2224_0002u64;
    let prompt: Vec<u32> = Vec::new();

    // 1 層 GDN のみ・長さ 0 の 0-token スナップショットを手組みする。
    // payload: tag(=GDN) + conv_len 0 + ssm_len 0。
    let mut payload = Vec::new();
    push_u32(&mut payload, 2);
    push_u64(&mut payload, 0);
    push_u64(&mut payload, 0);
    let bytes = craft(0, 1, 2, 1, fp, &prompt, &payload);
    assert_eq!(get_u64(&bytes, 32), 0, "n_tokens");
    assert_eq!(get_u64(&bytes, 56) as usize, payload.len(), "payload_len");
    assert_eq!(get_u64(&bytes, 64), checksum(&payload), "checksum");

    let path = write_bytes(dir.path(), "zero.kvsnap", &bytes);
    let mut dst = gdn_only_zero_cache();
    load(&mut dst, &path, fp, &prompt).expect("0-token GDN ストリームを拒否した");
    assert_eq!(dst.len(), 0);
    assert_eq!(dst.capacity(), 0, "0-token の復元で KV を確保した");
    assert_eq!(dst.gdn_slot_len(0), Some((0, 0)), "GDN スロットが消えた");
    match &dst.gdn_snapshot()[0] {
        Some((conv, ssm)) => {
            assert!(conv.is_empty());
            assert!(ssm.is_empty());
        }
        None => panic!("0-token の GDN 状態が None になった"),
    }
}

#[test]
fn multi_layer_roundtrip_is_bit_identical() {
    let _g = serial();
    let dir = TempDir::new("multi_layer");
    let prompt: Vec<u32> = vec![11, 12, 13];
    let fp = 0x2224_0003_0004_0005u64;
    let mut src = multi_layer_cache();
    fill(&mut src, prompt.len(), 0x20);
    assert_eq!(src.n_layers(), 6);
    assert_eq!(src.gdn_snapshot().iter().filter(|o| o.is_some()).count(), 2);

    let bytes = encode(&src, prompt.len(), fp, &prompt).expect("encode が失敗した");
    assert_eq!(&bytes[0..8], &MAGIC);
    assert_eq!(get_u32(&bytes, 8), VERSION);
    assert_eq!(get_u32(&bytes, 12) as usize, HEADER_LEN);
    assert_eq!(get_u64(&bytes, 16), fp);
    assert_eq!(get_u64(&bytes, 24), prompt_hash(&prompt));
    assert_eq!(get_u64(&bytes, 32) as usize, prompt.len());
    assert_eq!(get_u32(&bytes, 40) as usize, 6, "n_layers");
    assert_eq!(get_u32(&bytes, 44) as usize, 4, "kv_dim");
    assert_eq!(get_u32(&bytes, 48), 2, "gdn_layers");
    assert_eq!(get_u32(&bytes, 52), 0, "reserved");
    assert_eq!(
        get_u64(&bytes, 56) as usize,
        expected_payload_len(&src, prompt.len())
    );
    assert_eq!(get_u64(&bytes, 64), checksum(&bytes[HEADER_LEN..]));

    let path = save(&src, prompt.len(), dir.path(), fp, &prompt, 0).expect("save が失敗した");
    assert_eq!(path, snapshot_path_for(dir.path(), fp, &prompt));
    assert_eq!(
        fs::read(&path).unwrap(),
        bytes,
        "save は encode のバイト列を書く"
    );

    // 復元先は別内容で汚しておき、全層が置き換わることを確かめる。
    let mut dst = multi_layer_cache();
    fill(&mut dst, prompt.len(), 0x99);
    load(&mut dst, &path, fp, &prompt).expect("load が失敗した");
    assert_eq!(dst.len(), src.len());
    assert_eq!(
        cache_bits(&src, prompt.len()),
        cache_bits(&dst, prompt.len())
    );
    assert_eq!(gdn_bits(&src), gdn_bits(&dst));
    for layer in 0..dst.n_layers() {
        assert_eq!(dst.gdn_slot_len(layer), src.gdn_slot_len(layer));
    }
}

#[test]
fn empty_and_short_streams_are_rejected() {
    let _g = serial();
    let dir = TempDir::new("short");
    let prompt: Vec<u32> = vec![5, 6, 7, 8];
    let fp = 0x2224_0006u64;
    let mut src = multi_layer_cache();
    fill(&mut src, prompt.len(), 0x30);
    let good = encode(&src, prompt.len(), fp, &prompt).unwrap();

    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("zero_len", Vec::new()),
        ("one_byte", good[..1].to_vec()),
        ("magic_only", good[..8].to_vec()),
        ("version_only", good[..12].to_vec()),
        ("header_minus_one", good[..HEADER_LEN - 1].to_vec()),
    ];
    for (name, bytes) in cases {
        let path = write_bytes(dir.path(), &format!("{name}.kvsnap"), &bytes);
        let mut dst = multi_layer_cache();
        let err = load(&mut dst, &path, fp, &prompt).expect_err("短い入力を拒否しなかった");
        assert!(
            matches!(err, SnapshotError::Truncated { .. }),
            "{name}: Truncated を期待: {err}"
        );
        assert_cache_untouched(&dst, name);
    }

    // ヘッダ長ちょうどだが payload_len が実体 (0) と違う。
    let header_only = good[..HEADER_LEN].to_vec();
    let path = write_bytes(dir.path(), "header_only.kvsnap", &header_only);
    let mut dst = multi_layer_cache();
    let err = load(&mut dst, &path, fp, &prompt).expect_err("ヘッダのみを受け入れた");
    assert!(
        matches!(err, SnapshotError::LengthMismatch { declared, actual: 0 } if declared > 0),
        "{err}"
    );
    assert_cache_untouched(&dst, "header_only");
}

#[test]
fn bad_magic_streams_are_rejected_with_actual_magic() {
    let _g = serial();
    let dir = TempDir::new("magic");
    let prompt: Vec<u32> = vec![9, 10];
    let fp = 0x2224_0007u64;
    let mut src = kv_only_cache();
    fill(&mut src, prompt.len(), 0x40);
    let good = encode(&src, prompt.len(), fp, &prompt).unwrap();

    for i in 0..MAGIC.len() {
        let mut b = good.clone();
        b[i] ^= 0xff;
        let mut expected = MAGIC;
        expected[i] ^= 0xff;
        let path = write_bytes(dir.path(), &format!("magic_{i}.kvsnap"), &b);
        let mut dst = kv_only_cache();
        let err = load(&mut dst, &path, fp, &prompt).expect_err("壊れた magic を受け入れた");
        match err {
            SnapshotError::BadMagic(found) => assert_eq!(found, expected, "byte {i}"),
            other => panic!("byte {i}: BadMagic を期待: {other}"),
        }
        assert_cache_untouched(&dst, "magic");
    }

    // 全ゼロの 72 バイトは「短い」ではなく magic 不一致。
    let zeros = vec![0u8; HEADER_LEN];
    let path = write_bytes(dir.path(), "zeros.kvsnap", &zeros);
    let mut dst = kv_only_cache();
    let err = load(&mut dst, &path, fp, &prompt).expect_err("全ゼロヘッダを受け入れた");
    assert!(
        matches!(err, SnapshotError::BadMagic(m) if m == [0u8; 8]),
        "{err}"
    );
    assert_cache_untouched(&dst, "zeros");
}

#[test]
fn bad_version_streams_are_rejected_with_actual_version() {
    let _g = serial();
    let dir = TempDir::new("version");
    let prompt: Vec<u32> = vec![14, 15, 16];
    let fp = 0x2224_0008u64;
    let mut src = multi_layer_cache();
    fill(&mut src, prompt.len(), 0x50);
    let good = encode(&src, prompt.len(), fp, &prompt).unwrap();

    for ver in [0u32, 2, 3, u32::MAX] {
        let mut b = good.clone();
        put_u32(&mut b, 8, ver);
        let path = write_bytes(dir.path(), &format!("version_{ver}.kvsnap"), &b);
        let mut dst = multi_layer_cache();
        let err = load(&mut dst, &path, fp, &prompt).expect_err("未知 version を受け入れた");
        assert!(
            matches!(err, SnapshotError::UnsupportedVersion(v) if v == ver),
            "version {ver}: {err}"
        );
        assert_cache_untouched(&dst, "version");
    }
}

#[test]
fn corrupt_length_fields_fail_cleanly_without_large_allocation() {
    let _g = serial();
    let dir = TempDir::new("lengths");
    let prompt: Vec<u32> = vec![17, 18, 19];
    let fp = 0x2224_0009u64;
    let mut src = multi_layer_cache();
    fill(&mut src, prompt.len(), 0x60);
    let good = encode(&src, prompt.len(), fp, &prompt).unwrap();
    let payload_len = (good.len() - HEADER_LEN) as u64;

    // GDN スロット付きの 1 層キャッシュ (conv_len / ssm_len の詐称用)。
    let mut gsrc = KvCache::new(1, 2, 8);
    gsrc.attach_gdn_slot(0, 2, 3);
    fill(&mut gsrc, prompt.len(), 0x70);
    let ggood = encode(&gsrc, prompt.len(), fp, &prompt).unwrap();

    // (名前, 改変後バイト列, 期待するエラー判定)
    let mut cases: Vec<(&str, Vec<u8>, Box<dyn Fn(&SnapshotError) -> bool>)> = Vec::new();

    let mut b = good.clone();
    put_u64(&mut b, 56, u64::MAX);
    cases.push((
        "payload_len_max",
        b,
        Box::new(|e| {
            matches!(e, SnapshotError::LengthMismatch { declared, .. } if *declared == u64::MAX)
        }),
    ));

    let mut b = good.clone();
    put_u64(&mut b, 56, payload_len + 1);
    cases.push((
        "payload_len_plus_one",
        b,
        Box::new(move |e| {
            matches!(e, SnapshotError::LengthMismatch { declared, .. } if *declared == payload_len + 1)
        }),
    ));

    let mut b = good.clone();
    put_u64(&mut b, 32, 1u64 << 40);
    recompute_checksum(&mut b);
    cases.push((
        "n_tokens_huge",
        b,
        Box::new(|e| matches!(e, SnapshotError::Truncated { .. })),
    ));

    let mut b = good.clone();
    put_u64(&mut b, 32, u64::MAX);
    recompute_checksum(&mut b);
    cases.push((
        "n_tokens_max",
        b,
        Box::new(|e| matches!(e, SnapshotError::ShapeMismatch(_))),
    ));

    let mut b = good.clone();
    put_u32(&mut b, 40, 1 << 10);
    recompute_checksum(&mut b);
    cases.push((
        "n_layers_large",
        b,
        Box::new(|e| matches!(e, SnapshotError::Truncated { .. })),
    ));

    let mut b = ggood.clone();
    put_u64(&mut b, HEADER_LEN + 4, u64::MAX);
    recompute_checksum(&mut b);
    cases.push((
        "conv_len_max",
        b,
        Box::new(|e| matches!(e, SnapshotError::Truncated { .. })),
    ));

    let mut b = ggood.clone();
    put_u64(&mut b, HEADER_LEN + 4, 0);
    put_u64(&mut b, HEADER_LEN + 12, u64::MAX);
    recompute_checksum(&mut b);
    cases.push((
        "ssm_len_max",
        b,
        Box::new(|e| matches!(e, SnapshotError::Truncated { .. })),
    ));

    for (name, bytes, is_expected) in cases {
        let path = write_bytes(dir.path(), &format!("{name}.kvsnap"), &bytes);
        let mut dst = multi_layer_cache();
        let mut err_slot = None;
        let peak = measure_peak_growth(|| {
            err_slot = Some(load(&mut dst, &path, fp, &prompt));
        });
        let err = err_slot
            .expect("計測区間が実行されなかった")
            .expect_err("壊れた長さフィールドを受け入れた");
        assert!(is_expected(&err), "{name}: 予期しないエラー: {err}");
        assert!(
            peak < 1024 * 1024,
            "{name}: 1 MiB を超える確保 ({peak} バイト)"
        );
        assert_cache_untouched(&dst, name);
    }
}
