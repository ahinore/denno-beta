//! task 2627: `denno_engine::kv_snapshot` の層スケジュール混在・破損監査。
//!
//! FullAttention 層と GDN 層が混在する層スケジュールを複数作り、
//! 公開 API (`encode` / `save` / `load` / `KvCache`) だけで次を固定する。
//!
//! 1. 混在スケジュールの往復: どの並びでも KV と GDN がビット一致で戻り、
//!    payload の tag 列・層数・`gdn_layers`・`payload_len` が規則どおり。
//! 2. スケジュール違いの復元は `ShapeMismatch` で拒否し、復元先を触らない。
//! 3. 1 バイト反転の全数走査: checksum を含むヘッダは必ず弾き、無検証なのは
//!    reserved (offset 52..56) の 4 バイトだけであること。
//! 4. 切り詰め: ヘッダ未満は `Truncated`、ペイロード不足は `LengthMismatch`、
//!    長さを整合させた切り詰めは `Reader` が `Truncated` で止める。
//! 5. 過大な層ヘッダ: `n_layers = u32::MAX` やペイロード長を超える層数は
//!    巨大確保の前に拒否し、ペイロードに収まる過大層数は復元先との不一致で拒否。
//! 6. `n_tokens = 0` の tag 0 層を KV 層へ復元しようとすると `restore` の
//!    assert で panic していた (P2627 で `ShapeMismatch` に変更)。
//!
//! CPU-only・合成した小さな次元のみ・外部モデル不要。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{
    encode, load, prompt_hash, save, snapshot_path_for, SnapshotError, HEADER_LEN, MAGIC, VERSION,
};
use denno_engine::model::exp_stats::{FNV_OFFSET, FNV_PRIME};

// ===== 一時ディレクトリ =====

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "denno_kv_snap_compat_2627_{tag}_{}_{}",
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

fn read_u32(b: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

fn read_u64(b: &[u8], pos: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    v
}

/// 検証を通るヘッダ + 任意ペイロードのストリームを組み立てる。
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

/// 正規エンコード結果の payload を tag 列に沿って読み、tag の並びを返す。
fn walk_tags(bytes: &[u8], n_tokens: usize, kv_dim: usize) -> Vec<u32> {
    let payload = &bytes[HEADER_LEN..];
    let mut pos = 0usize;
    let mut tags = Vec::new();
    while pos < payload.len() {
        let tag = read_u32(payload, &mut pos);
        tags.push(tag);
        if tag & 1 != 0 {
            pos += 8 * n_tokens * kv_dim;
        }
        if tag & 2 != 0 {
            let cl = read_u64(payload, &mut pos) as usize;
            pos += 4 * cl;
            let sl = read_u64(payload, &mut pos) as usize;
            pos += 4 * sl;
        }
    }
    assert_eq!(pos, payload.len(), "tag 列がペイロード長と一致しない");
    tags
}

// ===== スケジュール付きキャッシュ =====

/// `(layer, conv_len, ssm_len)` の列を GDN 層として持つキャッシュ。
fn scheduled_cache(
    n_layers: usize,
    kv_dim: usize,
    max_len: usize,
    gdn: &[(usize, usize, usize)],
) -> KvCache {
    let mut c = KvCache::new(n_layers, kv_dim, max_len);
    for &(layer, cl, sl) in gdn {
        c.attach_gdn_slot(layer, cl, sl);
    }
    c
}

fn gdn_lens(gdn: &[(usize, usize, usize)], layer: usize) -> Option<(usize, usize)> {
    gdn.iter()
        .find(|&&(l, _, _)| l == layer)
        .map(|&(_, cl, sl)| (cl, sl))
}

/// KV 行と GDN 状態を NaN を含むビット列で埋める (丸めが起きない値の集合)。
fn fill(c: &mut KvCache, n: usize, salt: u32) {
    let dim = c.kv_dim();
    for layer in 0..c.n_layers() {
        if c.has_gdn_slot(layer) {
            continue;
        }
        let (k, v) = c.kv_bufs(layer, n);
        for i in 0..n * dim {
            let base = 0x3f80_0000u32
                .wrapping_add(salt.wrapping_mul(0x0101_0101))
                .wrapping_add((layer as u32) << 16)
                .wrapping_add(i as u32 * 0x11);
            k[i] = f32::from_bits(base);
            v[i] = f32::from_bits(base ^ 0x8000_0000);
        }
    }
    c.advance(n);
    for layer in 0..c.n_layers() {
        if let Some((conv, ssm)) = c.gdn_state_mut(layer) {
            for (i, x) in conv.iter_mut().enumerate() {
                // quiet NaN を含む (ビット一致でのみ比較する)
                *x = f32::from_bits(0x7fc0_1234u32 ^ (i as u32) ^ salt);
            }
            for (i, x) in ssm.iter_mut().enumerate() {
                *x = f32::from_bits(0xffc0_5678u32 ^ (i as u32));
            }
        }
    }
}

fn kv_bits(c: &KvCache, n: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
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

/// 失敗時に復元先が一切変わっていないこと (KV も GDN も)。
fn assert_untouched(c: &KvCache, tag: &str) {
    assert_eq!(c.len(), 0, "{tag}: 失敗時に len が変わった");
    assert_eq!(c.capacity(), 0, "{tag}: 失敗時に KV を確保した");
    for layer in 0..c.n_layers() {
        if let Some((conv, ssm)) = c.gdn_state_ref(layer) {
            assert!(
                conv.iter().all(|x| x.to_bits() == 0),
                "{tag}: 失敗時に GDN conv (layer {layer}) が変わった"
            );
            assert!(
                ssm.iter().all(|x| x.to_bits() == 0),
                "{tag}: 失敗時に GDN ssm (layer {layer}) が変わった"
            );
        }
    }
}

// ===== テスト =====

/// 混在スケジュールの往復と wire format の規則。
#[test]
fn mixed_schedules_roundtrip_bit_identical_and_layout_is_locked() {
    let schedules: &[&[(usize, usize, usize)]] = &[
        &[],
        &[(0, 2, 3)],
        &[(1, 3, 2)],
        &[(3, 2, 2)],
        &[(0, 2, 3), (2, 3, 2)],
        &[(1, 2, 3), (3, 3, 2)],
        &[(0, 2, 2), (1, 3, 3), (2, 2, 3), (3, 3, 2)],
    ];
    let n = 3usize;
    let dim = 2usize;
    let n_layers = 4usize;

    for (si, sched) in schedules.iter().enumerate() {
        let dir = TempDir::new(&format!("sched{si}"));
        let prompt: Vec<u32> = (0..n as u32).map(|i| 100 + i * 7 + si as u32).collect();
        let fp = 0x2627_1000 + si as u64;

        let mut src = scheduled_cache(n_layers, dim, 8, sched);
        fill(&mut src, n, 0x11 + si as u32);

        let bytes = encode(&src, n, fp, &prompt).expect("encode が失敗した");
        assert_eq!(
            u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize,
            sched.len(),
            "schedule {si}: ヘッダの gdn_layers"
        );
        assert_eq!(
            u64::from_le_bytes(bytes[56..64].try_into().unwrap()) as usize,
            bytes.len() - HEADER_LEN,
            "schedule {si}: ヘッダの payload_len"
        );

        let tags = walk_tags(&bytes, n, dim);
        assert_eq!(tags.len(), n_layers, "schedule {si}: 層数");
        let mut want_payload = 0usize;
        for layer in 0..n_layers {
            let has_gdn = gdn_lens(sched, layer).is_some();
            let want_tag = ((!has_gdn) as u32) | ((has_gdn as u32) << 1);
            assert_eq!(tags[layer], want_tag, "schedule {si}: layer {layer} の tag");
            want_payload += 4;
            if let Some((cl, sl)) = gdn_lens(sched, layer) {
                want_payload += 16 + 4 * (cl + sl);
            } else {
                want_payload += 8 * n * dim;
            }
        }
        assert_eq!(
            bytes.len() - HEADER_LEN,
            want_payload,
            "schedule {si}: payload 長"
        );

        let path = save(&src, n, dir.path(), fp, &prompt, 0).expect("save が失敗した");
        assert_eq!(path, snapshot_path_for(dir.path(), fp, &prompt));
        assert_eq!(fs::read(&path).unwrap(), bytes, "save と encode が違う");

        let mut dst = scheduled_cache(n_layers, dim, 8, sched);
        load(&mut dst, &path, fp, &prompt).expect("load が失敗した");
        assert_eq!(dst.len(), n, "schedule {si}: 復元後の len");
        assert_eq!(
            kv_bits(&src, n),
            kv_bits(&dst, n),
            "schedule {si}: KV がビット一致しない"
        );
        assert_eq!(
            gdn_bits(&src),
            gdn_bits(&dst),
            "schedule {si}: GDN がビット一致しない"
        );
    }
}

/// スケジュール違いの復元は拒否し、復元先を一切触らない。
#[test]
fn cross_schedule_restore_is_rejected_and_cache_untouched() {
    type Sched = &'static [(usize, usize, usize)];
    let cases: &[(Sched, Sched)] = &[
        (&[], &[(0, 2, 3)]),
        (&[(0, 2, 3)], &[]),
        (&[(0, 2, 3)], &[(1, 2, 3)]),
        (&[(0, 2, 3), (2, 3, 2)], &[(1, 2, 3), (3, 3, 2)]),
        // 同じ層が GDN でも conv/ssm 長が違えば形状不一致
        (&[(0, 2, 3)], &[(0, 3, 2)]),
    ];
    let n = 3usize;
    let dim = 2usize;

    for (ci, (src_sched, dst_sched)) in cases.iter().enumerate() {
        let dir = TempDir::new(&format!("cross{ci}"));
        let prompt: Vec<u32> = (0..n as u32).map(|i| 50 + i + ci as u32).collect();
        let fp = 0x2627_2000 + ci as u64;

        let mut src = scheduled_cache(4, dim, 8, src_sched);
        fill(&mut src, n, 0x21 + ci as u32);
        let path = save(&src, n, dir.path(), fp, &prompt, 0).expect("save が失敗した");

        let mut dst = scheduled_cache(4, dim, 8, dst_sched);
        let err =
            load(&mut dst, &path, fp, &prompt).expect_err("スケジュール違いの復元を受け入れた");
        assert!(
            matches!(err, SnapshotError::ShapeMismatch(_)),
            "case {ci}: ShapeMismatch を期待: {err}"
        );
        assert_untouched(&dst, &format!("cross{ci}"));
    }
}

/// 1 バイト反転の全数走査。ヘッダの reserved (52..56) も含めて全バイトが
/// 検証される (task 3052 で reserved != 0 を拒否するようになった)。
#[test]
fn single_byte_flip_is_caught_except_reserved_header_bytes() {
    let dir = TempDir::new("flip");
    let n = 2usize;
    let dim = 2usize;
    let n_layers = 3usize;
    let sched: &[(usize, usize, usize)] = &[(1, 2, 2)];
    let prompt = vec![7u32, 9];
    let fp = 0x2627_3000;

    let mut src = scheduled_cache(n_layers, dim, 8, sched);
    fill(&mut src, n, 0x31);
    let base = encode(&src, n, fp, &prompt).expect("encode が失敗した");
    let path = dir.path().join("flip.kvsnap");

    let mut ok_offsets = Vec::new();
    for off in 0..base.len() {
        let mut b = base.clone();
        b[off] ^= 0x01;
        fs::write(&path, &b).unwrap();
        let mut dst = scheduled_cache(n_layers, dim, 8, sched);
        match load(&mut dst, &path, fp, &prompt) {
            Ok(()) => ok_offsets.push(off),
            Err(_) => assert_untouched(&dst, &format!("flip off {off}")),
        }
    }
    assert_eq!(
        ok_offsets,
        Vec::<usize>::new(),
        "無検証で通るヘッダ領域がある (reserved も task 3052 で検証済みのはず)"
    );

    // チェックサム欄そのものの反転は必ず BadChecksum。
    for off in 64..72 {
        let mut b = base.clone();
        b[off] ^= 0x80;
        fs::write(&path, &b).unwrap();
        let mut dst = scheduled_cache(n_layers, dim, 8, sched);
        let err = load(&mut dst, &path, fp, &prompt).expect_err("checksum 欄の反転を受理した");
        match err {
            SnapshotError::BadChecksum { expected, actual } => {
                assert_ne!(expected, actual, "off {off}: 一致する checksum");
            }
            other => panic!("off {off}: BadChecksum を期待: {other}"),
        }
        assert_untouched(&dst, &format!("checksum flip off {off}"));
    }

    // ペイロードの各領域 (tag / K / V / conv_len / conv / ssm_len / ssm) の
    // 1 バイト反転も checksum で捕まる。
    for off in HEADER_LEN..base.len() {
        let mut b = base.clone();
        b[off] ^= 0x10;
        fs::write(&path, &b).unwrap();
        let mut dst = scheduled_cache(n_layers, dim, 8, sched);
        let err = load(&mut dst, &path, fp, &prompt).expect_err("ペイロード反転を受理した");
        assert!(
            matches!(err, SnapshotError::BadChecksum { .. }),
            "payload off {off}: BadChecksum を期待: {err}"
        );
        assert_untouched(&dst, &format!("payload flip off {off}"));
    }
}

/// 切り詰め: ヘッダ未満 / ペイロード不足 / 長さを整合させた切り詰め。
#[test]
fn truncated_payloads_are_rejected() {
    let dir = TempDir::new("trunc");
    let n = 2usize;
    let dim = 2usize;
    let n_layers = 3usize;
    let sched: &[(usize, usize, usize)] = &[(1, 2, 2)];
    let prompt = vec![4u32, 6];
    let fp = 0x2627_4000;

    let mut src = scheduled_cache(n_layers, dim, 8, sched);
    fill(&mut src, n, 0x41);
    let base = encode(&src, n, fp, &prompt).expect("encode が失敗した");
    let path = dir.path().join("trunc.kvsnap");

    // ヘッダ未満は Truncated。
    for t in [0usize, 1, 8, 40, 71] {
        fs::write(&path, &base[..t]).unwrap();
        let mut dst = scheduled_cache(n_layers, dim, 8, sched);
        let err = load(&mut dst, &path, fp, &prompt).expect_err("短いファイルを受理した");
        assert!(
            matches!(err, SnapshotError::Truncated { .. }),
            "t={t}: Truncated を期待: {err}"
        );
        assert_untouched(&dst, &format!("trunc {t}"));
    }

    // ヘッダはあるがペイロードが宣言より短い → LengthMismatch。
    for t in [HEADER_LEN, HEADER_LEN + 1, HEADER_LEN + 8, base.len() - 1] {
        fs::write(&path, &base[..t]).unwrap();
        let mut dst = scheduled_cache(n_layers, dim, 8, sched);
        let err = load(&mut dst, &path, fp, &prompt).expect_err("短いペイロードを受理した");
        assert!(
            matches!(err, SnapshotError::LengthMismatch { .. }),
            "t={t}: LengthMismatch を期待: {err}"
        );
        assert_untouched(&dst, &format!("trunc {t}"));
    }

    // payload_len と checksum を切り詰め長に合わせても、層の途中で止まる。
    let plen = base.len() - HEADER_LEN;
    for cut in [0usize, 1, 3, 4, 8, 11, 12, 35, 36, 37, 71, 72, plen - 1] {
        assert!(cut < plen);
        let mut b = base[..HEADER_LEN + cut].to_vec();
        b[56..64].copy_from_slice(&(cut as u64).to_le_bytes());
        b[64..72].copy_from_slice(&checksum(&base[HEADER_LEN..HEADER_LEN + cut]).to_le_bytes());
        fs::write(&path, &b).unwrap();
        let mut dst = scheduled_cache(n_layers, dim, 8, sched);
        let err = load(&mut dst, &path, fp, &prompt).expect_err("整合済み切り詰めを受理した");
        assert!(
            matches!(err, SnapshotError::Truncated { .. }),
            "cut={cut}: Truncated を期待: {err}"
        );
        assert_untouched(&dst, &format!("cut {cut}"));
    }
}

/// 過大な層ヘッダ・層数・GDN 長。
#[test]
fn oversized_layer_headers_are_rejected() {
    let prompt = vec![1u32, 2];
    let fp = 0x2627_5000;
    let dir = TempDir::new("oversized");
    let path = dir.path().join("big.kvsnap");

    // (a) n_layers = u32::MAX・ペイロード 0: 層数ガードが先に効く。
    let bytes = craft(prompt.len() as u64, u32::MAX, 2, 0, fp, &prompt, &[]);
    fs::write(&path, &bytes).unwrap();
    let mut dst = scheduled_cache(4, 2, 8, &[(1, 2, 2)]);
    let err = load(&mut dst, &path, fp, &prompt).expect_err("u32::MAX 層を受理した");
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
    assert_untouched(&dst, "u32::MAX layers");

    // (b) ペイロード長から導く上限を 1 だけ超える層数。
    let payload = vec![0u8; 8];
    let bytes = craft(prompt.len() as u64, 3, 2, 0, fp, &prompt, &payload);
    fs::write(&path, &bytes).unwrap();
    let mut dst = scheduled_cache(4, 2, 8, &[(1, 2, 2)]);
    let err = load(&mut dst, &path, fp, &prompt).expect_err("上限超過の層数を受理した");
    assert!(
        matches!(err, SnapshotError::Truncated { .. }),
        "Truncated を期待: {err}"
    );
    assert_untouched(&dst, "over payload layers");

    // (c) ペイロードには収まるが復元先より多い層数 (1000 層の tag 0)。
    let payload = vec![0u8; 4000];
    let bytes = craft(prompt.len() as u64, 1000, 2, 0, fp, &prompt, &payload);
    fs::write(&path, &bytes).unwrap();
    let mut dst = scheduled_cache(4, 2, 8, &[(1, 2, 2)]);
    let err = load(&mut dst, &path, fp, &prompt).expect_err("過大な層数を受理した");
    assert!(
        matches!(err, SnapshotError::ShapeMismatch(_)),
        "ShapeMismatch を期待: {err}"
    );
    assert_untouched(&dst, "1000 layers");

    // (d) gdn_layers > n_layers。
    let payload = vec![0u8; 8];
    let bytes = craft(prompt.len() as u64, 2, 2, 3, fp, &prompt, &payload);
    fs::write(&path, &bytes).unwrap();
    let mut dst = scheduled_cache(4, 2, 8, &[(1, 2, 2)]);
    let err = load(&mut dst, &path, fp, &prompt).expect_err("gdn_layers > n_layers を受理した");
    assert!(
        matches!(err, SnapshotError::ShapeMismatch(_)),
        "ShapeMismatch を期待: {err}"
    );
    assert_untouched(&dst, "gdn_layers over");

    // (e) n_layers = 0 でペイロードが余る。
    let payload = vec![0u8; 4];
    let bytes = craft(prompt.len() as u64, 0, 2, 0, fp, &prompt, &payload);
    fs::write(&path, &bytes).unwrap();
    let mut dst = scheduled_cache(4, 2, 8, &[(1, 2, 2)]);
    let err = load(&mut dst, &path, fp, &prompt).expect_err("余剰ペイロードを受理した");
    assert!(
        matches!(err, SnapshotError::LengthMismatch { .. }),
        "LengthMismatch を期待: {err}"
    );
    assert_untouched(&dst, "zero layers");

    // (f) GDN 層の conv_len / ssm_len を実体より巨大に偽造。
    for (name, huge) in [("conv", 1u64 << 40), ("ssm", 1u64 << 40)] {
        let mut payload = Vec::new();
        push_u32(&mut payload, 2);
        if name == "conv" {
            push_u64(&mut payload, huge);
            push_u64(&mut payload, 2);
        } else {
            push_u64(&mut payload, 2);
            for i in 0..2u32 {
                push_u32(&mut payload, i);
            }
            push_u64(&mut payload, huge);
        }
        let bytes = craft(prompt.len() as u64, 1, 2, 1, fp, &prompt, &payload);
        fs::write(&path, &bytes).unwrap();
        let mut dst = scheduled_cache(1, 2, 8, &[(0, 2, 2)]);
        let err = load(&mut dst, &path, fp, &prompt).expect_err("巨大な GDN 長を受理した");
        assert!(
            matches!(err, SnapshotError::Truncated { .. }),
            "{name}: Truncated を期待: {err}"
        );
        assert_untouched(&dst, name);
    }
}

/// `advance` だけして KV 行を確保していないキャッシュでも、encode は
/// slice 境界 panic せず `ShapeMismatch` を返す (P2627)。
#[test]
fn encode_rejects_unallocated_kv_rows() {
    // kv_bufs を一度も呼ばないので cap = 0 のまま len だけ進む。
    let mut c = KvCache::new(2, 3, 16);
    c.advance(2);
    let prompt = vec![1u32, 2];
    let err = encode(&c, 2, 7, &prompt).expect_err("未確保の KV 行で encode が成功した");
    assert!(
        matches!(err, SnapshotError::ShapeMismatch(_)),
        "ShapeMismatch を期待: {err}"
    );

    // 対照: 全層 GDN なら KV 行が無くても encode できる (KV スライスを通らない)。
    let mut g = KvCache::new(1, 3, 16);
    g.attach_gdn_slot(0, 2, 2);
    g.advance(2);
    let bytes = encode(&g, 2, 7, &prompt).expect("全層 GDN の encode が失敗した");
    assert_eq!(walk_tags(&bytes, 2, 3), vec![2]);
}

/// `n_tokens = 0` の tag 0 層を KV 層へ復元すると panic していた (P2627)。
#[test]
fn zero_token_tag_layer_into_kv_cache_is_rejected_not_panicking() {
    let dir = TempDir::new("zero_tag");
    let prompt: Vec<u32> = Vec::new();
    let fp = 0x2627_6000;

    // 2 層とも tag 0・n_tokens 0。復元先は 2 層とも KV (GDN スロット無し)。
    // この組み合わせだけが形状検証を全部通り抜け、旧実装では `restore` の
    // 「空スナップショット層は GDN 層のみ」assert で panic した。
    let payload = vec![0u8; 8];
    let bytes = craft(0, 2, 2, 0, fp, &prompt, &payload);
    let path = write_bytes(dir.path(), "zero_tag.kvsnap", &bytes);
    let mut dst = scheduled_cache(2, 2, 4, &[]);
    let err =
        load(&mut dst, &path, fp, &prompt).expect_err("0-token の tag 0 層を KV 層へ復元した");
    assert!(
        matches!(err, SnapshotError::ShapeMismatch(_)),
        "ShapeMismatch を期待: {err}"
    );
    assert_untouched(&dst, "zero_tag");

    // 対照: 0-token でも GDN 層 (tag 2, 長さ 0) は従来通り復元できる。
    let mut payload = Vec::new();
    push_u32(&mut payload, 2);
    push_u64(&mut payload, 0);
    push_u64(&mut payload, 0);
    let bytes = craft(0, 1, 2, 1, fp, &prompt, &payload);
    let path = write_bytes(dir.path(), "zero_gdn.kvsnap", &bytes);
    let mut dst = scheduled_cache(1, 2, 4, &[(0, 0, 0)]);
    load(&mut dst, &path, fp, &prompt).expect("0-token GDN ストリームを拒否した");
    assert_eq!(dst.len(), 0);
    assert_eq!(dst.capacity(), 0);
    assert_eq!(dst.gdn_slot_len(0), Some((0, 0)));
}
