//! task 1774: kv_snapshot の直列化・版・破損入力の公開 API 境界テスト。
//!
//! 対象は公開 API のみ (`encode` / `save` / `load` / 定数 / `KvCache`)。
//! - 空 (GDN スロット無し / 長さ 0 の GDN 状態) と充填済みの往復で、
//!   NaN を含む f32 のビット一致とヘッダのメタデータ保存を確認する。
//! - 空ファイル・magic / version / header_len 不一致・切り詰め・
//!   checksum / 長さ不一致・過大な宣言長を `Err` で拒否し、復元先の
//!   キャッシュを書き換えないことを確認する。
//! - 同じ状態の 2 回の直列化が同一バイト列になることを確認する。
//!
//! CPU-only・外部モデル不要・合成した小さな次元のみ。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{
    encode, load, prompt_hash, save, snapshot_path_for, SnapshotError, HEADER_LEN, MAGIC, VERSION,
};
use denno_engine::model::exp_stats::{FNV_OFFSET, FNV_PRIME};

static SEQ: AtomicU64 = AtomicU64::new(0);

/// テスト用の一時ディレクトリ (外部クレートを足さない・Drop で消す)。
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "denno_kv_snap_edge_1774_{tag}_{}_{}",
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

/// ヘッダの checksum フィールドを現在のペイロードに合わせ直す
/// (checksum より後段の検証を狙う破損ケース用)。
fn recompute_checksum(b: &mut [u8]) {
    let sum = checksum(&b[HEADER_LEN..]);
    put_u64(b, 64, sum);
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

/// 3 層・kv_dim 2・GDN スロット無し (空の SSM 状態)。
fn kv_only_cache() -> KvCache {
    KvCache::new(3, 2, 16)
}

/// 4 層・kv_dim 2。層 1 と 3 だけ GDN スロットを持つ。
fn mixed_cache() -> KvCache {
    let mut c = KvCache::new(4, 2, 16);
    c.attach_gdn_slot(1, 2, 3);
    c.attach_gdn_slot(3, 2, 3);
    c
}

/// 1 層・GDN スロットのみ (KV を持たない層) の小さなキャッシュ。
fn gdn_only_cache() -> KvCache {
    let mut c = KvCache::new(1, 2, 8);
    c.attach_gdn_slot(0, 2, 3);
    c
}

/// ビット列をそのまま f32 として入れる (NaN / -0.0 / 非正規化 / inf も往復対象)。
fn fill(c: &mut KvCache, n: usize, salt: u32) {
    let dim = c.kv_dim();
    for layer in 0..c.n_layers() {
        if c.has_gdn_slot(layer) {
            continue;
        }
        let (k, v) = c.kv_bufs(layer, n);
        for i in 0..n * dim {
            let kb = 0x3f80_0000u32
                .wrapping_add(salt)
                .wrapping_add((layer as u32) << 12)
                .wrapping_add((i as u32).wrapping_mul(0x1f));
            k[i] = f32::from_bits(kb);
            let vb = match i % 6 {
                0 => 0x8000_0000, // -0.0
                1 => 0x7fc0_0001, // NaN (ペイロードを保つ)
                2 => 0x0000_0001, // 非正規化数
                3 => 0xbf80_0000, // -1.0
                4 => 0x7f80_0000, // +inf
                _ => 0x3f00_0000u32.wrapping_add((i as u32) << 3),
            };
            v[i] = f32::from_bits(vb);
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

/// ヘッダの固定フィールドを検証する。
fn assert_header(bytes: &[u8], src: &KvCache, n: usize, fp: u64, prompt: &[u32]) {
    assert_eq!(&bytes[0..8], &MAGIC, "magic");
    assert_eq!(get_u32(bytes, 8), VERSION, "version");
    assert_eq!(get_u32(bytes, 12) as usize, HEADER_LEN, "header_len");
    assert_eq!(get_u64(bytes, 16), fp, "model fingerprint");
    assert_eq!(get_u64(bytes, 24), prompt_hash(prompt), "prompt hash");
    assert_eq!(get_u64(bytes, 32) as usize, n, "n_tokens");
    assert_eq!(get_u32(bytes, 40) as usize, src.n_layers(), "n_layers");
    assert_eq!(get_u32(bytes, 44) as usize, src.kv_dim(), "kv_dim");
    let gdn_layers = (0..src.n_layers()).filter(|&l| src.has_gdn_slot(l)).count();
    assert_eq!(get_u32(bytes, 48) as usize, gdn_layers, "gdn_layers");
    assert_eq!(get_u32(bytes, 52), 0, "reserved");
    assert_eq!(
        get_u64(bytes, 56) as usize,
        bytes.len() - HEADER_LEN,
        "payload_len"
    );
    assert_eq!(
        get_u64(bytes, 64),
        checksum(&bytes[HEADER_LEN..]),
        "payload checksum"
    );
    assert_eq!(
        get_u64(bytes, 56) as usize,
        expected_payload_len(src, n),
        "ペイロード長がエンコーダ仕様と違う"
    );
}

#[test]
fn roundtrip_empty_ssm_snapshot_is_bit_identical_and_deterministic() {
    let prompt: Vec<u32> = vec![3, 1, 4, 1, 5];
    let fp = 0x1111_2222_3333_4444u64;
    let mut src = kv_only_cache();
    fill(&mut src, prompt.len(), 0x10);
    assert!(
        src.gdn_snapshot().iter().all(Option::is_none),
        "このキャッシュは GDN スロットを持たない"
    );

    let bytes = encode(&src, prompt.len(), fp, &prompt).expect("encode が失敗した");
    assert_header(&bytes, &src, prompt.len(), fp, &prompt);
    assert_eq!(get_u32(&bytes, 48), 0, "gdn_layers は 0");
    assert_eq!(
        bytes,
        encode(&src, prompt.len(), fp, &prompt).unwrap(),
        "同一状態の直列化は決定的"
    );

    let dir_a = TempDir::new("kv_only_a");
    let dir_b = TempDir::new("kv_only_b");
    let path = save(&src, prompt.len(), dir_a.path(), fp, &prompt, 0).expect("save が失敗した");
    assert_eq!(path, snapshot_path_for(dir_a.path(), fp, &prompt));
    save(&src, prompt.len(), dir_b.path(), fp, &prompt, 0).unwrap();
    let file_a = fs::read(&path).unwrap();
    let file_b = fs::read(snapshot_path_for(dir_b.path(), fp, &prompt)).unwrap();
    assert_eq!(file_a, file_b, "同一状態の保存ファイルは同一バイト列");
    assert_eq!(file_a, bytes, "save は encode のバイト列をそのまま書く");

    let mut dst = kv_only_cache();
    load(&mut dst, &path, fp, &prompt).expect("load が失敗した");
    assert_eq!(dst.len(), src.len());
    assert_eq!(
        cache_bits(&src, prompt.len()),
        cache_bits(&dst, prompt.len()),
        "KV がビット一致しない"
    );
    assert_eq!(gdn_bits(&src), gdn_bits(&dst));
    dst.advance(1);
    assert_eq!(dst.len(), prompt.len() + 1);
}

#[test]
fn roundtrip_populated_kv_and_gdn_is_bit_identical() {
    let prompt: Vec<u32> = vec![9, 8, 7, 6, 5];
    let fp = 0xfeed_face_dead_beefu64;
    let mut src = mixed_cache();
    fill(&mut src, prompt.len(), 0x20);
    assert_eq!(src.gdn_snapshot().iter().filter(|o| o.is_some()).count(), 2);

    let bytes = encode(&src, prompt.len(), fp, &prompt).expect("encode が失敗した");
    assert_header(&bytes, &src, prompt.len(), fp, &prompt);
    assert_eq!(get_u32(&bytes, 48), 2, "gdn_layers は 2");

    // 復元先を別の内容で汚しておき、load が全層を置き換えることを確かめる。
    let mut dst = mixed_cache();
    fill(&mut dst, prompt.len(), 0x99);
    let dir = TempDir::new("mixed");
    let path = save(&src, prompt.len(), dir.path(), fp, &prompt, 0).unwrap();
    load(&mut dst, &path, fp, &prompt).expect("load が失敗した");

    assert_eq!(dst.len(), src.len());
    assert_eq!(
        cache_bits(&src, prompt.len()),
        cache_bits(&dst, prompt.len()),
        "KV がビット一致しない"
    );
    assert_eq!(gdn_bits(&src), gdn_bits(&dst), "GDN 状態がビット一致しない");
    for layer in 0..dst.n_layers() {
        assert_eq!(
            dst.gdn_slot_len(layer),
            src.gdn_slot_len(layer),
            "layer {layer} の GDN スロット形状"
        );
    }
}

#[test]
fn roundtrip_zero_length_gdn_state_is_preserved() {
    // GDN スロットはあるが conv / ssm が長さ 0 という境界。
    let mut src = KvCache::new(2, 3, 8);
    src.attach_gdn_slot(0, 0, 0);
    let prompt: Vec<u32> = vec![42, 43];
    fill(&mut src, prompt.len(), 0x30);

    let bytes = encode(&src, prompt.len(), 0x5151, &prompt).expect("encode が失敗した");
    assert_eq!(get_u32(&bytes, 48), 1, "長さ 0 でも GDN 層として数える");
    assert_eq!(
        get_u64(&bytes, 56) as usize,
        expected_payload_len(&src, prompt.len())
    );

    let dir = TempDir::new("zero_gdn");
    let path = save(&src, prompt.len(), dir.path(), 0x5151, &prompt, 0).unwrap();
    let mut dst = KvCache::new(2, 3, 8);
    dst.attach_gdn_slot(0, 0, 0);
    load(&mut dst, &path, 0x5151, &prompt).expect("load が失敗した");
    assert_eq!(
        cache_bits(&src, prompt.len()),
        cache_bits(&dst, prompt.len())
    );
    let restored = dst.gdn_snapshot();
    match &restored[0] {
        Some((conv, ssm)) => {
            assert!(conv.is_empty());
            assert!(ssm.is_empty());
        }
        None => panic!("長さ 0 の GDN スロットが消えた"),
    }
    assert!(restored[1].is_none());
}

#[test]
fn empty_and_missing_inputs_are_rejected() {
    let dir = TempDir::new("empty_inputs");
    let prompt: Vec<u32> = vec![1, 2, 3];
    let mut src = gdn_only_cache();
    fill(&mut src, prompt.len(), 0x40);
    let good = encode(&src, prompt.len(), 7, &prompt).unwrap();

    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("zero_len", Vec::new()),
        ("one_byte", good[..1].to_vec()),
        ("magic_only", good[..8].to_vec()),
        ("header_minus_one", good[..HEADER_LEN - 1].to_vec()),
    ];
    for (name, bytes) in cases {
        let path = write_bytes(dir.path(), &format!("{name}.kvsnap"), &bytes);
        let mut dst = gdn_only_cache();
        let err = load(&mut dst, &path, 7, &prompt).expect_err("空/短い入力を拒否しなかった");
        assert!(
            matches!(err, SnapshotError::Truncated { .. }),
            "{name}: Truncated を期待: {err}"
        );
        assert_eq!(dst.len(), 0, "{name}: 失敗時にキャッシュが書き換わった");
        assert_eq!(dst.capacity(), 0, "{name}: 失敗時にバッファを確保した");
    }

    // ヘッダだけが構造的に整合した「層 0 個」の空ペイロード。
    // decode は通るが、復元先 (1 層) と層数が合わないので ShapeMismatch。
    let mut empty_payload = good[..HEADER_LEN].to_vec();
    put_u32(&mut empty_payload, 40, 0); // n_layers
    put_u32(&mut empty_payload, 48, 0); // gdn_layers
    put_u64(&mut empty_payload, 56, 0); // payload_len
    put_u64(&mut empty_payload, 64, checksum(&[]));
    let path = write_bytes(dir.path(), "empty_payload.kvsnap", &empty_payload);
    let mut dst = gdn_only_cache();
    let err = load(&mut dst, &path, 7, &prompt).expect_err("空ペイロードを拒否しなかった");
    assert!(
        matches!(err, SnapshotError::ShapeMismatch(_)),
        "空ペイロード: ShapeMismatch を期待: {err}"
    );
    assert_eq!(dst.len(), 0);

    // 存在しないファイルは Io エラー。
    let missing = dir.path().join("does-not-exist.kvsnap");
    let mut dst = gdn_only_cache();
    let err = load(&mut dst, &missing, 7, &prompt).expect_err("無いファイルを読めてしまった");
    assert!(matches!(err, SnapshotError::Io(_)), "{err}");
}

#[test]
fn bad_magic_version_and_header_len_are_rejected() {
    let dir = TempDir::new("magic_version");
    let prompt: Vec<u32> = vec![4, 5];
    let mut src = mixed_cache();
    fill(&mut src, prompt.len(), 0x50);
    let good = encode(&src, prompt.len(), 3, &prompt).unwrap();

    for i in 0..MAGIC.len() {
        let mut b = good.clone();
        b[i] ^= 0xff;
        let path = write_bytes(dir.path(), &format!("magic_{i}.kvsnap"), &b);
        let mut dst = mixed_cache();
        let err = load(&mut dst, &path, 3, &prompt).expect_err("壊れた magic を受け入れた");
        assert!(matches!(err, SnapshotError::BadMagic(_)), "byte {i}: {err}");
        assert_eq!(dst.len(), 0);
    }

    for ver in [0u32, VERSION + 1, u32::MAX] {
        let mut b = good.clone();
        put_u32(&mut b, 8, ver);
        let path = write_bytes(dir.path(), &format!("version_{ver}.kvsnap"), &b);
        let mut dst = mixed_cache();
        let err = load(&mut dst, &path, 3, &prompt).expect_err("未知 version を受け入れた");
        assert!(
            matches!(err, SnapshotError::UnsupportedVersion(v) if v == ver),
            "UnsupportedVersion({ver}) を期待: {err}"
        );
        assert_eq!(dst.len(), 0);
    }

    for header_len in [
        0u32,
        (HEADER_LEN - 1) as u32,
        (HEADER_LEN + 1) as u32,
        u32::MAX,
    ] {
        let mut b = good.clone();
        put_u32(&mut b, 12, header_len);
        let path = write_bytes(dir.path(), &format!("hlen_{header_len}.kvsnap"), &b);
        let mut dst = mixed_cache();
        let err = load(&mut dst, &path, 3, &prompt).expect_err("不正な header_len を受け入れた");
        assert!(
            matches!(err, SnapshotError::ShapeMismatch(_)),
            "header_len {header_len}: {err}"
        );
        assert_eq!(dst.len(), 0);
    }
}

#[test]
fn truncated_payload_and_length_mismatch_are_rejected() {
    let dir = TempDir::new("truncated");
    let prompt: Vec<u32> = vec![6, 7, 8];
    let mut src = mixed_cache();
    fill(&mut src, prompt.len(), 0x60);
    let good = encode(&src, prompt.len(), 11, &prompt).unwrap();
    let payload_len = good.len() - HEADER_LEN;

    let cuts: Vec<(&str, usize)> = vec![
        ("header_only", HEADER_LEN),
        ("first_payload_byte", HEADER_LEN + 1),
        ("half_payload", HEADER_LEN + payload_len / 2),
        ("last_byte_missing", good.len() - 1),
    ];
    for (name, cut) in cuts {
        let path = write_bytes(dir.path(), &format!("{name}.kvsnap"), &good[..cut]);
        let mut dst = mixed_cache();
        let err = load(&mut dst, &path, 11, &prompt).expect_err("切り詰めを受け入れた");
        assert!(
            matches!(
                err,
                SnapshotError::LengthMismatch { .. } | SnapshotError::Truncated { .. }
            ),
            "{name}: 長さ系エラーを期待: {err}"
        );
        assert_eq!(dst.len(), 0, "{name}: 失敗時にキャッシュが書き換わった");
        assert_eq!(dst.capacity(), 0, "{name}: 失敗時にバッファを確保した");
    }

    for (name, declared) in [
        ("u64_max", u64::MAX),
        ("actual_plus_one", payload_len as u64 + 1),
        ("zero", 0u64),
    ] {
        let mut b = good.clone();
        put_u64(&mut b, 56, declared);
        let path = write_bytes(dir.path(), &format!("len_{name}.kvsnap"), &b);
        let mut dst = mixed_cache();
        let err = load(&mut dst, &path, 11, &prompt).expect_err("不正な payload_len を受け入れた");
        assert!(
            matches!(err, SnapshotError::LengthMismatch { declared: d, .. } if d == declared),
            "{name}: LengthMismatch({declared}) を期待: {err}"
        );
        assert_eq!(dst.len(), 0);
        assert_eq!(dst.capacity(), 0);
    }
}

#[test]
fn checksum_mismatch_is_rejected_and_leaves_cache_untouched() {
    let dir = TempDir::new("checksum");
    let prompt: Vec<u32> = vec![21, 22, 23, 24];
    let mut src = mixed_cache();
    fill(&mut src, prompt.len(), 0x70);
    let good = encode(&src, prompt.len(), 13, &prompt).unwrap();

    // 復元先を汚しておき、失敗時にビット単位で不変であることを確かめる。
    let mut dst = mixed_cache();
    fill(&mut dst, prompt.len(), 0xaa);
    let before = cache_bits(&dst, prompt.len());
    let before_gdn = gdn_bits(&dst);

    let mut b = good.clone();
    let last = b.len() - 1;
    b[last] ^= 0x01;
    let path = write_bytes(dir.path(), "payload_flip.kvsnap", &b);
    match load(&mut dst, &path, 13, &prompt).expect_err("破損ペイロードを受け入れた") {
        SnapshotError::BadChecksum { expected, actual } => assert_ne!(expected, actual),
        other => panic!("BadChecksum を期待: {other}"),
    }

    let mut b = good.clone();
    let bad_sum = get_u64(&b, 64) ^ 0xdead_beef;
    put_u64(&mut b, 64, bad_sum);
    let path = write_bytes(dir.path(), "checksum_field.kvsnap", &b);
    let err = load(&mut dst, &path, 13, &prompt).expect_err("checksum 改竄を受け入れた");
    assert!(matches!(err, SnapshotError::BadChecksum { .. }), "{err}");

    // GDN ペイロード領域 (末尾側) の破損も checksum で落ちる。
    let mut b = good.clone();
    let gdn_byte = b.len() - 5;
    b[gdn_byte] ^= 0x80;
    let path = write_bytes(dir.path(), "gdn_flip.kvsnap", &b);
    let err = load(&mut dst, &path, 13, &prompt).expect_err("GDN 破損を受け入れた");
    assert!(matches!(err, SnapshotError::BadChecksum { .. }), "{err}");

    assert_eq!(
        cache_bits(&dst, prompt.len()),
        before,
        "失敗で KV が変わった"
    );
    assert_eq!(gdn_bits(&dst), before_gdn, "失敗で GDN が変わった");
    assert_eq!(dst.len(), prompt.len());
}

#[test]
fn oversized_declared_lengths_fail_without_allocating_destination() {
    let dir = TempDir::new("oversized");
    let prompt: Vec<u32> = vec![31, 32, 33];
    let mut src = mixed_cache();
    fill(&mut src, prompt.len(), 0x80);
    let good = encode(&src, prompt.len(), 17, &prompt).unwrap();

    // 1) payload_len = u64::MAX: 実体長との比較が先なので確保しない。
    let mut b = good.clone();
    put_u64(&mut b, 56, u64::MAX);
    let path = write_bytes(dir.path(), "payload_len_max.kvsnap", &b);
    let mut dst = mixed_cache();
    let err = load(&mut dst, &path, 17, &prompt).expect_err("u64::MAX の payload_len を受け入れた");
    assert!(
        matches!(err, SnapshotError::LengthMismatch { declared, .. } if declared == u64::MAX),
        "{err}"
    );
    assert_eq!(dst.len(), 0);
    assert_eq!(dst.capacity(), 0);

    // 2) n_tokens = 2^40 (checksum は実ペイロードで再計算) → 読み出しで Truncated。
    let mut b = good.clone();
    put_u64(&mut b, 32, 1u64 << 40);
    recompute_checksum(&mut b);
    let path = write_bytes(dir.path(), "n_tokens_huge.kvsnap", &b);
    let mut dst = mixed_cache();
    let err = load(&mut dst, &path, 17, &prompt).expect_err("巨大 n_tokens を受け入れた");
    assert!(matches!(err, SnapshotError::Truncated { .. }), "{err}");
    assert_eq!(dst.len(), 0);
    assert_eq!(dst.capacity(), 0);

    // 3) n_layers = 2^20 (checksum 再計算) → 最初の層タグ読み出しで Truncated。
    //    n_layers の明示上限は無いが、層ごとのタグ読み出しが先に尽きる。
    let mut b = good.clone();
    put_u32(&mut b, 40, 1 << 20);
    recompute_checksum(&mut b);
    let path = write_bytes(dir.path(), "n_layers_huge.kvsnap", &b);
    let mut dst = mixed_cache();
    let err = load(&mut dst, &path, 17, &prompt).expect_err("巨大 n_layers を受け入れた");
    assert!(matches!(err, SnapshotError::Truncated { .. }), "{err}");
    assert_eq!(dst.len(), 0);
    assert_eq!(dst.capacity(), 0);

    // 4) GDN の conv_len / ssm_len を u64::MAX に詐称 (checksum 再計算)。
    let mut gsrc = gdn_only_cache();
    fill(&mut gsrc, prompt.len(), 0x90);
    let ggood = encode(&gsrc, prompt.len(), 17, &prompt).unwrap();

    let mut b = ggood.clone();
    put_u64(&mut b, HEADER_LEN + 4, u64::MAX); // conv_len
    recompute_checksum(&mut b);
    let path = write_bytes(dir.path(), "conv_len_max.kvsnap", &b);
    let mut dst = gdn_only_cache();
    let err = load(&mut dst, &path, 17, &prompt).expect_err("u64::MAX の conv_len を受け入れた");
    assert!(matches!(err, SnapshotError::Truncated { .. }), "{err}");
    assert_eq!(dst.len(), 0);
    assert_eq!(dst.capacity(), 0);

    let mut b = ggood.clone();
    put_u64(&mut b, HEADER_LEN + 4, 0); // conv_len 0
    put_u64(&mut b, HEADER_LEN + 12, u64::MAX); // ssm_len
    recompute_checksum(&mut b);
    let path = write_bytes(dir.path(), "ssm_len_max.kvsnap", &b);
    let mut dst = gdn_only_cache();
    let err = load(&mut dst, &path, 17, &prompt).expect_err("u64::MAX の ssm_len を受け入れた");
    assert!(matches!(err, SnapshotError::Truncated { .. }), "{err}");
    assert_eq!(dst.len(), 0);
    assert_eq!(dst.capacity(), 0);
}
