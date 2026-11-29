//! task 3052: KV スナップショット (`kv_snapshot.rs`) の形式版・切り詰め・
//! 巨大長プレフィックス・境界検査の監査。
//!
//! 対象は公開 API (`encode` / `save` / `load` / `prompt_hash` /
//! `snapshot_path_for` / `total_bytes` / `prune_to_budget` /
//! `dir_from_value` / `quota_mb_from_value`) のみ。`decode` は非公開なので、
//! `save` が書いたファイルをバイト列として作り直して `load` に食わせる。
//!
//! 固定する不変条件:
//! 1. **パニックしない**: ヘッダ / ペイロードのどのバイトを壊しても、
//!    `load` は `Err` を返すか、正当なスナップショットとして `Ok` を返す。
//!    プロセス abort (過剰確保) もしない。
//! 2. **失敗時に復元先が変わらない**: `Err` のとき、復元先キャッシュの
//!    len / K / V / GDN 状態は 1 ビットも動かない (P2447 の契約)。
//! 3. **ヘッダの全フィールドが検証される**: magic / version / header_len /
//!    model fingerprint / prompt hash / n_tokens / n_layers / kv_dim /
//!    gdn_layers / payload_len / payload checksum のどれを壊しても、
//!    対応する variant で弾かれる (無検査のフィールドを作らない)。
//! 4. **ビット一致往復**: NaN (符号・payload 違い) / -0.0 / 非正規数を含む
//!    f32 が 1 ビットも変わらずに戻る。GDN 再帰状態も同様。
//! 5. **決定性**: 同じ入力からは常に同じバイト列 (checksum も同じ)。
//!
//! CPU のみ。乱数は固定種の xorshift64* だけ。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{
    dir_from_value, encode, load, prompt_hash, quota_mb_from_value, save, snapshot_path_for,
    SnapshotError, DEFAULT_QUOTA_MB, HEADER_LEN, MAGIC, VERSION,
};

// ---------------------------------------------------------------------------
// ヘッダのオフセット (形式の番人。ヘッダ長は 72 で固定)
// ---------------------------------------------------------------------------

const OFF_VERSION: usize = 8;
const OFF_HEADER_LEN: usize = 12;
const OFF_MODEL_FP: usize = 16;
const OFF_PROMPT_HASH: usize = 24;
const OFF_N_TOKENS: usize = 32;
const OFF_N_LAYERS: usize = 40;
const OFF_KV_DIM: usize = 44;
const OFF_GDN_LAYERS: usize = 48;
const OFF_RESERVED: usize = 52;
const OFF_PAYLOAD_LEN: usize = 56;
const OFF_CHECKSUM: usize = 64;

// ---------------------------------------------------------------------------
// 小さなキャッシュ (2 層 KV + 2 層 GDN) とバイト列ヘルパ
// ---------------------------------------------------------------------------

const KV_DIM: usize = 3;
const N_LAYERS: usize = 4;
const GDN_CONV: usize = 2;
const GDN_SSM: usize = 3;
const FP: u64 = 0xdead_beef_1234_5678;

fn tmpdir(name: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let d = std::env::temp_dir().join(format!(
        "denno_kv_snap_3052_{name}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn bits_to_f32(b: u32) -> f32 {
    f32::from_bits(b)
}

/// NaN (符号・payload 違い) / -0.0 / 非正規数を含むビット列で埋めたキャッシュ。
fn filled_cache(n_tokens: usize) -> KvCache {
    let mut c = KvCache::new(N_LAYERS, KV_DIM, 32);
    c.attach_gdn_slot(0, GDN_CONV, GDN_SSM);
    c.attach_gdn_slot(2, GDN_CONV, GDN_SSM);
    // ビット列の見本: 通常の正数 / -0.0 / 非正規数 / NaN (payload 付き)。
    let seeds = [
        0x3f80_0000u32, // 1.0
        0x8000_0000,    // -0.0
        0x0000_0001,    // 最小の非正規数
        0x7fc0_1234,    // NaN (payload 付き)
        0xff80_0001,    // -Inf ではなく負の NaN
        0x7f7f_ffff,    // f32::MAX
    ];
    for layer in 0..N_LAYERS {
        if c.has_gdn_slot(layer) {
            continue;
        }
        let (k, v) = c.kv_bufs(layer, n_tokens);
        for i in 0..n_tokens * KV_DIM {
            k[i] = bits_to_f32(seeds[(layer * 7 + i) % seeds.len()] ^ ((i as u32) << 9));
            v[i] = bits_to_f32(seeds[(layer * 3 + i + 1) % seeds.len()] ^ ((i as u32) << 5));
        }
    }
    c.advance(n_tokens);
    for layer in [0usize, 2] {
        let (conv, ssm) = c.gdn_state_mut(layer).unwrap();
        conv.copy_from_slice(&[f32::NAN, -0.0]);
        ssm[0] = f32::from_bits(0x7fc0_1234);
        ssm[1] = f32::from_bits(0x0000_0001);
        ssm[2] = -1.5;
    }
    c
}

/// 復元先の「前の会話」を表すキャッシュ (失敗時に動かないことの確認用)。
fn prior_cache(n_tokens: usize) -> KvCache {
    let mut c = KvCache::new(N_LAYERS, KV_DIM, 32);
    c.attach_gdn_slot(0, GDN_CONV, GDN_SSM);
    c.attach_gdn_slot(2, GDN_CONV, GDN_SSM);
    for layer in 0..N_LAYERS {
        if c.has_gdn_slot(layer) {
            continue;
        }
        let (k, v) = c.kv_bufs(layer, n_tokens);
        for i in 0..n_tokens * KV_DIM {
            k[i] = 100.0 + i as f32;
            v[i] = -100.0 - i as f32;
        }
    }
    c.advance(n_tokens);
    for layer in [0usize, 2] {
        let (conv, ssm) = c.gdn_state_mut(layer).unwrap();
        conv.copy_from_slice(&[7.0, 8.0]);
        ssm.copy_from_slice(&[9.0, 10.0, 11.0]);
    }
    c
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

/// キャッシュの観測可能な状態 (失敗時に不変であることの比較用)。
fn cache_state(
    c: &KvCache,
) -> (
    usize,
    usize,
    Vec<Vec<u32>>,
    Vec<Vec<u32>>,
    Vec<Option<(Vec<u32>, Vec<u32>)>>,
) {
    let len = c.len();
    let (k, v) = if len == 0 {
        (Vec::new(), Vec::new())
    } else {
        kv_bits(c, len)
    };
    (len, c.capacity(), k, v, gdn_bits(c))
}

// ---------------------------------------------------------------------------
// FNV-1a 64 (チェックサムの再計算。kv_snapshot 内部と同じ式)
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv(h0: u64, b: &[u8]) -> u64 {
    let mut h = h0;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn put_u64_at(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn put_u32_at(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

/// `payload_len` と checksum を今のペイロードから計算し直す。
/// これを通すと checksum ゲートを越えて、ペイロード内部の検証まで届く。
fn repair(b: &mut Vec<u8>) {
    let payload_len = (b.len() - HEADER_LEN) as u64;
    put_u64_at(b, OFF_PAYLOAD_LEN, payload_len);
    let sum = fnv(FNV_OFFSET, &b[HEADER_LEN..]);
    put_u64_at(b, OFF_CHECKSUM, sum);
}

/// 元ファイルのバイト列 (5 トークン・FP・prompt 固定)。
fn base_snapshot() -> (Vec<u32>, Vec<u8>) {
    let dir = tmpdir("base");
    let prompt: Vec<u32> = vec![11, 22, 33, 44, 55];
    let src = filled_cache(prompt.len());
    let path = save(&src, prompt.len(), &dir, FP, &prompt, 0).unwrap();
    let bytes = fs::read(&path).unwrap();
    fs::remove_dir_all(&dir).ok();
    (prompt, bytes)
}

/// ペイロードの層タグ位置 (固定レイアウトを歩いて求める)。
fn tag_offsets(bytes: &[u8], n_tokens: usize) -> Vec<usize> {
    let kv_elems = n_tokens * KV_DIM;
    let mut off = HEADER_LEN;
    let mut out = Vec::new();
    for _ in 0..N_LAYERS {
        out.push(off);
        let tag = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        off += 4;
        if tag & 1 != 0 {
            off += 8 * kv_elems;
        }
        if tag & 2 != 0 {
            let conv_len = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as usize;
            off += 8 + 4 * conv_len;
            let ssm_len = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as usize;
            off += 8 + 4 * ssm_len;
        }
    }
    assert_eq!(
        off,
        bytes.len(),
        "ペイロードの歩き切りがファイル長と合わない"
    );
    out
}

/// `load` を 1 回走らせ、復元先が壊れていないことを確かめる。
/// 戻り値は結果 (Ok/Err)。Err のときはキャッシュが完全に不変であることを要求する。
fn try_load(bytes: &[u8], prompt: &[u32], label: &str) -> Result<(), SnapshotError> {
    let dir = tmpdir("mut");
    let path = dir.join("mut.kvsnap");
    fs::write(&path, bytes).unwrap();
    let mut dst = prior_cache(3);
    let before = cache_state(&dst);
    let r = load(&mut dst, &path, FP, prompt);
    if r.is_err() {
        assert_eq!(
            before,
            cache_state(&dst),
            "{label}: 失敗時に復元先が変わった"
        );
    }
    fs::remove_dir_all(&dir).ok();
    r
}

// ---------------------------------------------------------------------------
// 1. 往復のビット一致
// ---------------------------------------------------------------------------

#[test]
fn roundtrip_is_bit_identical_including_nan_and_gdn() {
    let dir = tmpdir("roundtrip");
    let prompt: Vec<u32> = vec![11, 22, 33, 44, 55];
    let src = filled_cache(prompt.len());
    let path = save(&src, prompt.len(), &dir, FP, &prompt, 0).unwrap();
    let mut dst = KvCache::new(N_LAYERS, KV_DIM, 32);
    dst.attach_gdn_slot(0, GDN_CONV, GDN_SSM);
    dst.attach_gdn_slot(2, GDN_CONV, GDN_SSM);
    load(&mut dst, &path, FP, &prompt).unwrap();
    assert_eq!(dst.len(), prompt.len());
    assert_eq!(kv_bits(&src, prompt.len()), kv_bits(&dst, prompt.len()));
    assert_eq!(gdn_bits(&src), gdn_bits(&dst), "GDN 状態がビット一致しない");
    // NaN の符号・payload が保存されていること (単に NaN であるだけでは不十分)。
    let (k, _) = kv_bits(&dst, prompt.len());
    let any_nan_payload = k.iter().flatten().any(|b| {
        let f = f32::from_bits(*b);
        f.is_nan() && (b & 0x007f_ffff) != 0
    });
    assert!(any_nan_payload, "NaN の payload ビットが失われた");
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn encode_is_deterministic_and_header_is_stable() {
    let (prompt, b1) = base_snapshot();
    let src = filled_cache(prompt.len());
    let b2 = encode(&src, prompt.len(), FP, &prompt).unwrap();
    assert_eq!(b1, b2, "同じ入力から違うバイト列が出た");
    assert_eq!(HEADER_LEN, 72);
    assert_eq!(&b1[0..8], &MAGIC);
    assert_eq!(&b1[0..8], b"DNKVSNAP");
    assert_eq!(u32::from_le_bytes(b1[8..12].try_into().unwrap()), VERSION);
    assert_eq!(
        u32::from_le_bytes(b1[OFF_HEADER_LEN..OFF_HEADER_LEN + 4].try_into().unwrap()) as usize,
        HEADER_LEN
    );
    assert_eq!(
        u64::from_le_bytes(b1[OFF_MODEL_FP..OFF_MODEL_FP + 8].try_into().unwrap()),
        FP
    );
    assert_eq!(
        u64::from_le_bytes(b1[OFF_PROMPT_HASH..OFF_PROMPT_HASH + 8].try_into().unwrap()),
        prompt_hash(&prompt)
    );
    assert_eq!(
        u64::from_le_bytes(b1[OFF_N_TOKENS..OFF_N_TOKENS + 8].try_into().unwrap()) as usize,
        prompt.len()
    );
    assert_eq!(
        u32::from_le_bytes(b1[OFF_N_LAYERS..OFF_N_LAYERS + 4].try_into().unwrap()) as usize,
        N_LAYERS
    );
    assert_eq!(
        u32::from_le_bytes(b1[OFF_KV_DIM..OFF_KV_DIM + 4].try_into().unwrap()) as usize,
        KV_DIM
    );
    assert_eq!(
        u32::from_le_bytes(b1[OFF_GDN_LAYERS..OFF_GDN_LAYERS + 4].try_into().unwrap()),
        2
    );
    assert_eq!(
        u32::from_le_bytes(b1[OFF_RESERVED..OFF_RESERVED + 4].try_into().unwrap()),
        0
    );
    assert_eq!(
        u64::from_le_bytes(b1[OFF_PAYLOAD_LEN..OFF_PAYLOAD_LEN + 8].try_into().unwrap()) as usize,
        b1.len() - HEADER_LEN
    );
    assert_eq!(
        u64::from_le_bytes(b1[OFF_CHECKSUM..OFF_CHECKSUM + 8].try_into().unwrap()),
        fnv(FNV_OFFSET, &b1[HEADER_LEN..]),
        "ヘッダの checksum がペイロードの FNV と違う"
    );
}

// ---------------------------------------------------------------------------
// 2. magic / version / header_len
// ---------------------------------------------------------------------------

#[test]
fn magic_is_rejected_at_every_byte_offset() {
    let (prompt, base) = base_snapshot();
    for i in 0..8 {
        let mut b = base.clone();
        b[i] ^= 0x01;
        let e = try_load(&b, &prompt, "magic").unwrap_err();
        assert!(matches!(e, SnapshotError::BadMagic(_)), "offset {i}: {e}");
    }
    // 先頭 8 バイトがまるごと別物でも BadMagic (表示に生バイトを出さない)。
    let mut b = base.clone();
    b[..8].copy_from_slice(b"NOTASNAP");
    let e = try_load(&b, &prompt, "magic-all").unwrap_err();
    assert!(matches!(e, SnapshotError::BadMagic(_)));
    let shown = format!("{e} {e:?}");
    assert!(
        !shown.contains("NOTASNA") && !shown.contains("78,79,84,65"),
        "BadMagic の表示に生バイトが載っている: {shown}"
    );
}

#[test]
fn version_field_is_checked_exactly() {
    let (prompt, base) = base_snapshot();
    for v in [0u32, 2, 3, VERSION.wrapping_add(1), u32::MAX] {
        let mut b = base.clone();
        put_u32_at(&mut b, OFF_VERSION, v);
        let e = try_load(&b, &prompt, "version").unwrap_err();
        match e {
            SnapshotError::UnsupportedVersion(got) => assert_eq!(got, v),
            other => panic!("version {v}: UnsupportedVersion を期待: {other}"),
        }
    }
    // 現行 version は通る。
    let mut b = base.clone();
    put_u32_at(&mut b, OFF_VERSION, VERSION);
    try_load(&b, &prompt, "version-ok").unwrap();
}

#[test]
fn header_len_field_is_checked() {
    let (prompt, base) = base_snapshot();
    for hl in [0u32, 1, 71, 73, 144, u32::MAX] {
        let mut b = base.clone();
        put_u32_at(&mut b, OFF_HEADER_LEN, hl);
        let e = try_load(&b, &prompt, "header_len").unwrap_err();
        assert!(
            matches!(e, SnapshotError::ShapeMismatch(_)),
            "header_len {hl}: {e}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 切り詰め (ヘッダ未満 / ペイロード途中)
// ---------------------------------------------------------------------------

#[test]
fn every_truncation_prefix_is_rejected_without_panic() {
    let (prompt, base) = base_snapshot();
    let n = base.len();
    // ヘッダ未満は Truncated、ヘッダ以上で短いのは LengthMismatch。
    for len in 0..HEADER_LEN {
        let e = try_load(&base[..len], &prompt, "trunc-header").unwrap_err();
        assert!(
            matches!(e, SnapshotError::Truncated { .. }),
            "len {len}: {e}"
        );
    }
    for len in HEADER_LEN..n {
        let e = try_load(&base[..len], &prompt, "trunc-payload").unwrap_err();
        assert!(
            matches!(e, SnapshotError::LengthMismatch { .. }),
            "len {len}: {e}"
        );
    }
    // 末尾 1 バイトずつ削る (ペイロード末尾は ssm の f32)。
    for cut in 1..=8usize {
        let e = try_load(&base[..n - cut], &prompt, "trunc-tail").unwrap_err();
        assert!(
            matches!(e, SnapshotError::LengthMismatch { .. }),
            "cut {cut}: {e}"
        );
    }
    // 完全なバイト列は通る。
    try_load(&base, &prompt, "full").unwrap();
}

#[test]
fn declared_payload_len_must_match_the_file() {
    let (prompt, base) = base_snapshot();
    let real = (base.len() - HEADER_LEN) as u64;
    for declared in [real - 1, real + 1, 0, u64::MAX, 1u64 << 40] {
        let mut b = base.clone();
        put_u64_at(&mut b, OFF_PAYLOAD_LEN, declared);
        let e = try_load(&b, &prompt, "payload_len").unwrap_err();
        match e {
            SnapshotError::LengthMismatch {
                declared: d,
                actual,
            } => {
                assert_eq!(d, declared);
                assert_eq!(actual, real);
            }
            other => panic!("payload_len {declared}: LengthMismatch を期待: {other}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 壊れた層数・ヘッド数 (過剰確保しないこと)
// ---------------------------------------------------------------------------

#[test]
fn huge_layer_count_is_rejected_without_over_allocating() {
    let (prompt, base) = base_snapshot();
    // u32::MAX 層を宣言しても、ペイロード長から導いた上限で即座に弾かれる。
    for n_layers in [u32::MAX, u32::MAX / 2, 0x0100_0000, (base.len() / 4) as u32] {
        let mut b = base.clone();
        put_u32_at(&mut b, OFF_N_LAYERS, n_layers);
        let e = try_load(&b, &prompt, "n_layers").unwrap_err();
        assert!(
            matches!(
                e,
                SnapshotError::Truncated { .. } | SnapshotError::ShapeMismatch(_)
            ),
            "n_layers {n_layers}: {e}"
        );
    }
    // 0 層 (タグも無い) は「層を読み切ったが余りがある」として弾かれる。
    let mut b = base.clone();
    put_u32_at(&mut b, OFF_N_LAYERS, 0);
    put_u32_at(&mut b, OFF_GDN_LAYERS, 0);
    repair(&mut b);
    let e = try_load(&b, &prompt, "n_layers-0").unwrap_err();
    assert!(
        matches!(
            e,
            SnapshotError::LengthMismatch { .. } | SnapshotError::ShapeMismatch(_)
        ),
        "{e}"
    );
}

#[test]
fn kv_dim_zero_and_huge_are_rejected() {
    let (prompt, base) = base_snapshot();
    let mut b = base.clone();
    put_u32_at(&mut b, OFF_KV_DIM, 0);
    let e = try_load(&b, &prompt, "kv_dim-0").unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");

    // kv_dim を増やすとペイロードが足りなくなる (過剰確保せず Truncated)。
    for kv_dim in [KV_DIM as u32 + 1, 1 << 20, u32::MAX] {
        let mut b = base.clone();
        put_u32_at(&mut b, OFF_KV_DIM, kv_dim);
        let e = try_load(&b, &prompt, "kv_dim-big").unwrap_err();
        assert!(
            matches!(
                e,
                SnapshotError::Truncated { .. }
                    | SnapshotError::ShapeMismatch(_)
                    | SnapshotError::PromptMismatch { .. }
            ),
            "kv_dim {kv_dim}: {e}"
        );
    }
}

#[test]
fn huge_token_count_is_rejected() {
    let (prompt, base) = base_snapshot();
    // n_tokens * kv_dim が usize で溢れる組み合わせ。
    for n_tokens in [u64::MAX, u64::MAX / 2, 1u64 << 62] {
        let mut b = base.clone();
        put_u64_at(&mut b, OFF_N_TOKENS, n_tokens);
        let e = try_load(&b, &prompt, "n_tokens").unwrap_err();
        assert!(
            matches!(
                e,
                SnapshotError::ShapeMismatch(_) | SnapshotError::Truncated { .. }
            ),
            "n_tokens {n_tokens}: {e}"
        );
    }
    // 溢れないが巨大 (1<<40) → ペイロードが足りない。
    let mut b = base.clone();
    put_u64_at(&mut b, OFF_N_TOKENS, 1u64 << 40);
    let e = try_load(&b, &prompt, "n_tokens-big").unwrap_err();
    assert!(matches!(e, SnapshotError::Truncated { .. }), "{e}");
    // n_tokens だけ 1 増やすと、KV 層の f32 数がずれてタグの歩きが壊れる。
    let mut b = base.clone();
    put_u64_at(&mut b, OFF_N_TOKENS, prompt.len() as u64 + 1);
    let e = try_load(&b, &prompt, "n_tokens+1").unwrap_err();
    assert!(
        matches!(
            e,
            SnapshotError::PromptMismatch { .. }
                | SnapshotError::Truncated { .. }
                | SnapshotError::ShapeMismatch(_)
        ),
        "{e}"
    );
}

#[test]
fn gdn_layer_count_is_cross_checked() {
    let (prompt, base) = base_snapshot();
    // 宣言 > n_layers。
    for gdn_layers in [3u32, N_LAYERS as u32, u32::MAX] {
        let mut b = base.clone();
        put_u32_at(&mut b, OFF_GDN_LAYERS, gdn_layers);
        let e = try_load(&b, &prompt, "gdn_layers").unwrap_err();
        assert!(
            matches!(e, SnapshotError::ShapeMismatch(_)),
            "{gdn_layers}: {e}"
        );
    }
    // 宣言 0 (実体 2) は checksum を通しても弾かれる。
    let mut b = base.clone();
    put_u32_at(&mut b, OFF_GDN_LAYERS, 0);
    repair(&mut b);
    let e = try_load(&b, &prompt, "gdn_layers-0").unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
}

// ---------------------------------------------------------------------------
// 5. ペイロード内部 (checksum を直した上での検証)
// ---------------------------------------------------------------------------

#[test]
fn payload_tag_bits_are_validated() {
    let (prompt, base) = base_snapshot();
    let tags = tag_offsets(&base, prompt.len());
    // 未知ビット (bit2 以上)。
    for bit in [4u32, 8, 0x8000_0000, 0xffff_fffc] {
        let mut b = base.clone();
        let t = u32::from_le_bytes(b[tags[1]..tags[1] + 4].try_into().unwrap());
        put_u32_at(&mut b, tags[1], t | bit);
        repair(&mut b);
        let e = try_load(&b, &prompt, "tag-unknown").unwrap_err();
        assert!(
            matches!(e, SnapshotError::ShapeMismatch(_)),
            "bit {bit:#x}: {e}"
        );
    }
    // KV と GDN の同時ビット (GDN 層 0 に KV を立てる)。
    let mut b = base.clone();
    let t = u32::from_le_bytes(b[tags[0]..tags[0] + 4].try_into().unwrap());
    assert_eq!(t & 1, 0, "層 0 は GDN 層のはず");
    put_u32_at(&mut b, tags[0], t | 1);
    repair(&mut b);
    let e = try_load(&b, &prompt, "tag-both").unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");

    // KV 層 (層 1) の GDN ビットを立てる。
    let mut b = base.clone();
    let t = u32::from_le_bytes(b[tags[1]..tags[1] + 4].try_into().unwrap());
    put_u32_at(&mut b, tags[1], t | 2);
    repair(&mut b);
    let e = try_load(&b, &prompt, "tag-kv+gdn").unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
}

#[test]
fn kv_tag_with_zero_tokens_is_rejected() {
    let (prompt, base) = base_snapshot();
    let mut b = base.clone();
    put_u64_at(&mut b, OFF_N_TOKENS, 0);
    repair(&mut b);
    let e = try_load(&b, &prompt, "n_tokens-0").unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
}

#[test]
fn gdn_length_prefixes_are_bounds_checked() {
    let (prompt, base) = base_snapshot();
    let tags = tag_offsets(&base, prompt.len());
    // 層 0 の conv_len 位置 = tag + 4。
    let conv_len_off = tags[0] + 4;
    for len in [u64::MAX, u64::MAX / 4, 1u64 << 62, (1u64 << 61) + 1] {
        let mut b = base.clone();
        put_u64_at(&mut b, conv_len_off, len);
        repair(&mut b);
        let e = try_load(&b, &prompt, "gdn-conv-len").unwrap_err();
        assert!(
            matches!(e, SnapshotError::Truncated { .. }),
            "conv_len {len}: {e}"
        );
    }
    // conv_len を 1 増やすと f32 が 1 個ずれ、後段が壊れる (パニックしない)。
    let mut b = base.clone();
    put_u64_at(&mut b, conv_len_off, GDN_CONV as u64 + 1);
    repair(&mut b);
    let e = try_load(&b, &prompt, "gdn-conv+1").unwrap_err();
    assert!(
        matches!(
            e,
            SnapshotError::ShapeMismatch(_)
                | SnapshotError::LengthMismatch { .. }
                | SnapshotError::Truncated { .. }
                | SnapshotError::BadChecksum { .. }
        ),
        "{e}"
    );
}

#[test]
fn gdn_shape_must_match_the_destination() {
    let dir = tmpdir("gdn_shape");
    let prompt = vec![1u32, 2, 3];
    let src = filled_cache(prompt.len());
    let path = save(&src, prompt.len(), &dir, FP, &prompt, 0).unwrap();
    // conv 長だけ違う復元先。
    let mut dst = KvCache::new(N_LAYERS, KV_DIM, 32);
    dst.attach_gdn_slot(0, GDN_CONV + 1, GDN_SSM);
    dst.attach_gdn_slot(2, GDN_CONV, GDN_SSM);
    let e = load(&mut dst, &path, FP, &prompt).unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
    assert_eq!(dst.len(), 0);
    // ssm 長だけ違う復元先。
    let mut dst = KvCache::new(N_LAYERS, KV_DIM, 32);
    dst.attach_gdn_slot(0, GDN_CONV, GDN_SSM);
    dst.attach_gdn_slot(2, GDN_CONV, GDN_SSM + 1);
    let e = load(&mut dst, &path, FP, &prompt).unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
    // GDN スロットを持たない復元先。
    let mut plain = KvCache::new(N_LAYERS, KV_DIM, 32);
    let e = load(&mut plain, &path, FP, &prompt).unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
    assert_eq!(plain.len(), 0);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn trailing_bytes_beyond_the_layers_are_rejected() {
    let (prompt, base) = base_snapshot();
    // 末尾に 4 バイト足して payload_len と checksum を直すと、
    // 「層を読み切ったが余りがある」経路に入る。
    let mut b = base.clone();
    b.extend_from_slice(&[0xaa; 4]);
    repair(&mut b);
    let e = try_load(&b, &prompt, "trailing").unwrap_err();
    assert!(matches!(e, SnapshotError::LengthMismatch { .. }), "{e}");
}

// ---------------------------------------------------------------------------
// 6. 指紋・プロンプトの取り違え
// ---------------------------------------------------------------------------

#[test]
fn model_and_prompt_mismatch_leave_cache_untouched() {
    let (prompt, base) = base_snapshot();
    let mut b = base.clone();
    put_u64_at(&mut b, OFF_MODEL_FP, FP ^ 1);
    let e = try_load(&b, &prompt, "model-fp").unwrap_err();
    match e {
        SnapshotError::ModelMismatch { expected, found } => {
            assert_eq!(expected, FP);
            assert_eq!(found, FP ^ 1);
        }
        other => panic!("ModelMismatch を期待: {other}"),
    }

    let mut b = base.clone();
    put_u64_at(&mut b, OFF_PROMPT_HASH, prompt_hash(&prompt) ^ 1);
    let e = try_load(&b, &prompt, "prompt-hash").unwrap_err();
    assert!(matches!(e, SnapshotError::PromptMismatch { .. }), "{e}");

    // 同じ長さで 1 トークンだけ違うプロンプト (ファイルは無傷)。
    let mut p2 = prompt.clone();
    p2[2] ^= 1;
    let e = try_load(&base, &p2, "prompt-diff").unwrap_err();
    assert!(matches!(e, SnapshotError::PromptMismatch { .. }), "{e}");

    // 長さが違うプロンプト。
    let mut p3 = prompt.clone();
    p3.push(99);
    let e = try_load(&base, &p3, "prompt-longer").unwrap_err();
    assert!(matches!(e, SnapshotError::PromptMismatch { .. }), "{e}");
}

#[test]
fn destination_shape_mismatch_is_rejected() {
    let dir = tmpdir("dst_shape");
    let prompt = vec![1u32, 2, 3];
    let path = save(
        &filled_cache(prompt.len()),
        prompt.len(),
        &dir,
        FP,
        &prompt,
        0,
    )
    .unwrap();
    // 層数違い。
    let mut dst = KvCache::new(N_LAYERS + 1, KV_DIM, 32);
    let e = load(&mut dst, &path, FP, &prompt).unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
    // kv_dim 違い。
    let mut dst = KvCache::new(N_LAYERS, KV_DIM + 1, 32);
    let e = load(&mut dst, &path, FP, &prompt).unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
    // max_len 不足 (n_tokens > max_len)。
    let mut dst = KvCache::new(N_LAYERS, KV_DIM, prompt.len() - 1);
    dst.attach_gdn_slot(0, GDN_CONV, GDN_SSM);
    dst.attach_gdn_slot(2, GDN_CONV, GDN_SSM);
    let e = load(&mut dst, &path, FP, &prompt).unwrap_err();
    assert!(matches!(e, SnapshotError::ShapeMismatch(_)), "{e}");
    assert_eq!(dst.len(), 0);
    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 7. 単一バイト / ランダム破壊のファズ (パニックしないことの掃引)
// ---------------------------------------------------------------------------

#[test]
fn single_byte_mutations_never_panic() {
    let (prompt, base) = base_snapshot();
    // ヘッダは payload checksum の対象外なので、1 バイト壊しても checksum は
    // 通ってしまい、フィールドごとの検証だけが頼りになる。ここでは
    // 「ヘッダのどのバイトを壊しても必ず Err」を要求する (無検査のフィールドを
    // 作らないことの番人。reserved も task 3052 で検査対象にした)。
    for off in 0..HEADER_LEN {
        for mask in [0x01u8, 0x80, 0xff] {
            let mut b = base.clone();
            b[off] ^= mask;
            let r = try_load(&b, &prompt, "header-byte");
            assert!(
                r.is_err(),
                "ヘッダ offset {off} (mask {mask:#x}) の破壊が通った"
            );
        }
    }
    // ペイロードは checksum が守る: 1 バイト壊すだけで必ず Err。
    for off in HEADER_LEN..base.len() {
        for mask in [0x01u8, 0x80, 0xff] {
            let mut b = base.clone();
            b[off] ^= mask;
            let e = try_load(&b, &prompt, "payload-byte").unwrap_err();
            assert!(
                matches!(e, SnapshotError::BadChecksum { .. }),
                "offset {off}: {e}"
            );
        }
    }
    // checksum を直した場合はペイロードの中身次第 (f32 のビットを変えただけなら
    // 正当なスナップショット)。パニックしないことと、通ったら長さが合うことだけ見る。
    for off in HEADER_LEN..base.len() {
        let mut b = base.clone();
        b[off] ^= 0xff;
        repair(&mut b);
        match try_load(&b, &prompt, "payload-byte-repaired") {
            Ok(()) => {
                let dir = tmpdir("single-ok");
                let p = dir.join("x.kvsnap");
                fs::write(&p, &b).unwrap();
                let mut dst = prior_cache(3);
                load(&mut dst, &p, FP, &prompt).unwrap();
                assert_eq!(dst.len(), prompt.len());
                fs::remove_dir_all(&dir).ok();
            }
            Err(_) => {}
        }
    }
    // 無傷のバイト列は通る (上の掃引が「全部弾く」実装になっていないことの確認)。
    try_load(&base, &prompt, "clean").unwrap();
}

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
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn random_mutations_with_checksum_repair_never_panic() {
    let (prompt, base) = base_snapshot();
    let mut rng = Rng::new(0x3052_0001);
    let mut ok = 0usize;
    for iter in 0..600 {
        let mut b = base.clone();
        let edits = 1 + rng.below(4);
        for _ in 0..edits {
            let off = rng.below(b.len());
            let mask = (rng.next() & 0xff) as u8 | 1;
            b[off] ^= mask;
        }
        // 半分はヘッダも含めて checksum を直す (深い検証まで届かせる)。
        if iter % 2 == 0 {
            repair(&mut b);
        }
        if try_load(&b, &prompt, "random").is_ok() {
            ok += 1;
        }
    }
    assert!(ok < 600, "ランダム破壊が全部通った");
}

#[test]
fn payload_body_mutations_with_repaired_checksum_never_panic() {
    let (prompt, base) = base_snapshot();
    let mut rng = Rng::new(0x3052_0002);
    for _ in 0..400 {
        let mut b = base.clone();
        // ペイロード本体 (タグ以外の f32 / 長さ) を 1..3 バイト壊す。
        let off = HEADER_LEN + rng.below(b.len() - HEADER_LEN);
        b[off] ^= (rng.next() & 0xff) as u8 | 1;
        repair(&mut b);
        let _ = try_load(&b, &prompt, "payload-body");
    }
    // ペイロードの f32 を壊しただけなら (チェックサムを直せば) 通ってよい。
    let mut b = base.clone();
    let last = b.len() - 1;
    b[last] ^= 0x01;
    repair(&mut b);
    try_load(&b, &prompt, "payload-float").unwrap();
}

// ---------------------------------------------------------------------------
// 8. ゲートとクォータの純関数 (既定 off の確認)
// ---------------------------------------------------------------------------

#[test]
fn env_parsing_defaults_to_off_and_512_mib() {
    assert_eq!(dir_from_value(None), None);
    assert_eq!(dir_from_value(Some("")), None);
    assert_eq!(dir_from_value(Some(" \t ")), None);
    assert_eq!(
        dir_from_value(Some(" /tmp/kv-snap ")),
        Some(PathBuf::from("/tmp/kv-snap"))
    );
    assert_eq!(quota_mb_from_value(None), DEFAULT_QUOTA_MB);
    assert_eq!(quota_mb_from_value(Some("0")), 0);
    assert_eq!(quota_mb_from_value(Some("-1")), DEFAULT_QUOTA_MB);
    assert_eq!(quota_mb_from_value(Some("not-a-number")), DEFAULT_QUOTA_MB);
}

#[test]
fn snapshot_path_is_keyed_by_model_prompt_and_length() {
    let d = Path::new("/tmp/kv-snap-3052");
    let a = snapshot_path_for(d, 1, &[1, 2, 3]);
    assert_eq!(a, snapshot_path_for(d, 1, &[1, 2, 3]));
    assert_ne!(a, snapshot_path_for(d, 2, &[1, 2, 3]));
    assert_ne!(a, snapshot_path_for(d, 1, &[1, 2, 4]));
    assert_ne!(a, snapshot_path_for(d, 1, &[1, 2, 3, 4]));
    let name = a.file_name().unwrap().to_str().unwrap();
    assert!(name.ends_with(".kvsnap"), "{name}");
    assert!(name.starts_with(&format!("{:016x}-{:016x}-3.", 1, prompt_hash(&[1, 2, 3]))));
}
