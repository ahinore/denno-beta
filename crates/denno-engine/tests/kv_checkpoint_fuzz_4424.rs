//! task 4424: hybrid GDN + full-attention KV snapshot / checkpoint の
//! 往復・破損入力・ロールバック監査 (CPU 専用・外部モデルなし)。
//!
//! 固定する契約 (公開 API だけを使う):
//!  - hybrid キャッシュ (GDN スロット + full attention KV) の `encode` /
//!    `save` / `load` が、系列長 1 / 17 / 256 で K・V・GDN 状態を **ビット一致**で
//!    往復する。復元後も続きを書いて再拡張できる。
//!  - `encode` は n_tokens = 0 を ShapeMismatch で拒否し、ディスクに何も書かない。
//!  - 有効なスナップショットを「ヘッダ/本体の全境界」で切り詰めても、
//!    また全バイトを 1 バイトずつ反転しても、`load` は必ず `Err` を返し
//!    パニックせず、復元先キャッシュを書き換えない。
//!  - ヘッダの magic / version / 次元 / 長さを u32::MAX・u64::MAX・usize::MAX
//!    などに詐称した (checksum は正しく付け直した) ブロブは、小さい割り当てで
//!    クリーンに `Err` になる (OOM・panic なし)。
//!  - full attention のみのキャッシュは mid-prefix へロールバック (truncate) でき、
//!    0 や途中長へ巻き戻した後に書き直しても、古い末尾状態が新しい更新へ
//!    影響しない。GDN スロットを持つキャッシュの位置巻き戻しは拒否される。

use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{
    encode, load, prompt_hash, save, SnapshotError, HEADER_LEN, MAGIC, VERSION,
};

// ---------------------------------------------------------------------------
// 決定的な合成キャッシュ
// ---------------------------------------------------------------------------

/// 層構成: `gdn` は (layer, conv_len, ssm_len)。それ以外の層は full attention。
#[derive(Clone)]
struct Shape {
    n_layers: usize,
    kv_dim: usize,
    max_len: usize,
    gdn: Vec<(usize, usize, usize)>,
}

impl Shape {
    fn is_gdn(&self, layer: usize) -> bool {
        self.gdn.iter().any(|&(l, _, _)| l == layer)
    }
    fn first_kv_layer(&self) -> usize {
        (0..self.n_layers)
            .find(|&l| !self.is_gdn(l))
            .expect("KV 層が無い")
    }
}

fn hybrid() -> Shape {
    Shape {
        n_layers: 6,
        kv_dim: 4,
        max_len: 1024,
        gdn: vec![(0, 3, 5), (2, 2, 3), (4, 4, 2)],
    }
}

fn plain() -> Shape {
    Shape {
        n_layers: 4,
        kv_dim: 3,
        max_len: 256,
        gdn: vec![],
    }
}

fn k_bits(seed: u64, layer: usize, i: usize) -> u32 {
    0x3f00_0000u32
        .wrapping_add(seed as u32)
        .wrapping_add((layer as u32) << 12)
        .wrapping_add((i as u32).wrapping_mul(0x0011_0001))
}

fn v_bits(seed: u64, layer: usize, i: usize) -> u32 {
    0xbf00_0000u32
        .wrapping_add(seed as u32)
        .wrapping_add((layer as u32) << 13)
        .wrapping_add((i as u32).wrapping_mul(0x0007_0003))
}

fn gdn_bits(seed: u64, layer: usize, i: usize, tag: u32) -> u32 {
    0x4000_0000u32
        .wrapping_add(seed as u32)
        .wrapping_add((layer as u32) << 8)
        .wrapping_add((i as u32).wrapping_mul(0x0013_0005))
        .wrapping_add(tag)
}

/// 空キャッシュに GDN スロットを付け、`n_tokens` 行 + 現在の GDN 状態を
/// 決定的なビット列で埋める。KV 行には NaN / -0.0 も混ぜる (ビット往復用)。
fn make_cache(shape: &Shape, n_tokens: usize, seed: u64) -> KvCache {
    let mut c = KvCache::new(shape.n_layers, shape.kv_dim, shape.max_len);
    for &(l, cl, sl) in &shape.gdn {
        c.attach_gdn_slot(l, cl, sl);
    }
    if n_tokens > 0 {
        let first = shape.first_kv_layer();
        let _ = c.kv_bufs(first, n_tokens);
        for layer in 0..shape.n_layers {
            if shape.is_gdn(layer) {
                continue;
            }
            let (k, v) = c.kv_bufs(layer, 0);
            for i in 0..n_tokens * shape.kv_dim {
                k[i] = f32::from_bits(k_bits(seed, layer, i));
                v[i] = f32::from_bits(v_bits(seed, layer, i));
            }
            // 特殊ビット列 (NaN / -0.0) を必ず通す
            k[0] = f32::from_bits(0x7fc0_1234);
            v[0] = f32::from_bits(0x8000_0000);
        }
        c.advance(n_tokens);
    }
    for &(l, cl, sl) in &shape.gdn {
        let (conv, ssm) = c.gdn_state_mut(l).unwrap();
        for i in 0..cl {
            conv[i] = f32::from_bits(gdn_bits(seed, l, i, 0x1));
        }
        for i in 0..sl {
            ssm[i] = f32::from_bits(gdn_bits(seed, l, i, 0x2));
        }
        // 非有限値も通す
        if cl > 0 {
            conv[cl - 1] = f32::NAN;
        }
        if sl > 0 {
            ssm[sl - 1] = -0.0;
        }
    }
    c
}

fn kv_bits_all(c: &KvCache, n: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let (k, v) = c.snapshot(n);
    let to_bits = |rows: &[Vec<f32>]| {
        rows.iter()
            .map(|r| r.iter().map(|x| x.to_bits()).collect())
            .collect()
    };
    (to_bits(&k), to_bits(&v))
}

fn gdn_bits_all(c: &KvCache) -> Vec<Option<(Vec<u32>, Vec<u32>)>> {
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

fn prompt_of(n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| (i as u32).wrapping_mul(7).wrapping_add(3))
        .collect()
}

const FP: u64 = 0xdead_beef_4424_0001;

// ---------------------------------------------------------------------------
// 一時ディレクトリ
// ---------------------------------------------------------------------------

static DIR_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn tmpdir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "denno_kvckpt_4424_{name}_{}_{}",
        std::process::id(),
        DIR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

// ---------------------------------------------------------------------------
// 1. hybrid 往復 (長さ 1 / 17 / 256) と再拡張
// ---------------------------------------------------------------------------

#[test]
fn hybrid_roundtrip_is_bit_identical_at_all_lengths() {
    let shape = hybrid();
    for &len in &[1usize, 17, 256] {
        let dir = tmpdir("roundtrip");
        let prompt = prompt_of(len);
        let src = make_cache(&shape, len, 0x51 + len as u64);

        // encode は決定論的
        let e1 = encode(&src, len, FP, &prompt).unwrap();
        let e2 = encode(&src, len, FP, &prompt).unwrap();
        assert_eq!(e1, e2, "len={len}: encode が決定論的でない");

        let path = save(&src, len, &dir, FP, &prompt, 0).unwrap();
        assert!(path.exists(), "len={len}: 保存ファイルが無い");

        let mut dst = make_cache(&shape, 0, 0);
        load(&mut dst, &path, FP, &prompt).unwrap();
        assert_eq!(dst.len(), len, "len={len}: 復元後の系列長が違う");
        assert_eq!(
            kv_bits_all(&src, len),
            kv_bits_all(&dst, len),
            "len={len}: K/V がビット一致しない"
        );
        assert_eq!(
            gdn_bits_all(&src),
            gdn_bits_all(&dst),
            "len={len}: GDN 状態がビット一致しない"
        );

        // 復元後も続きを書いて再拡張できる
        let first = shape.first_kv_layer();
        {
            let (k, _) = dst.kv_bufs(first, 1);
            for d in 0..shape.kv_dim {
                k[len * shape.kv_dim + d] = 1000.0 + d as f32;
            }
        }
        dst.advance(1);
        assert_eq!(dst.len(), len + 1, "len={len}: 再拡張できない");
        let (k, _) = dst.kv_bufs_ref(first);
        for d in 0..shape.kv_dim {
            assert_eq!(k[len * shape.kv_dim + d], 1000.0 + d as f32);
        }
        // 先頭の行は壊れていない
        assert_eq!(
            kv_bits_all(&src, len).0,
            kv_bits_all(&dst, len).0,
            "len={len}: 再拡張で先頭行が壊れた"
        );

        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn zero_length_snapshot_is_rejected_cleanly() {
    let shape = hybrid();
    let dir = tmpdir("zero_len");
    // len 0 のキャッシュ (GDN スロットは付くが状態だけ)
    let c = make_cache(&shape, 0, 9);
    let e = encode(&c, 0, FP, &[]).unwrap_err();
    assert!(
        matches!(e, SnapshotError::ShapeMismatch(_)),
        "n_tokens=0 が ShapeMismatch で拒否されない: {e}"
    );
    // save も Err で、ファイルを残さない
    let r = save(&c, 0, &dir, FP, &[], 0);
    assert!(r.is_err(), "n_tokens=0 の save が成功した");
    let files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap())
        .collect();
    assert!(
        files.is_empty(),
        "n_tokens=0 で書き込みが発生した: {files:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 2. mid-prefix ロールバックと再拡張 (full attention のみ)
// ---------------------------------------------------------------------------

/// 層 `layer` の [start, start+count) 行を `tag` 由来の新しいビット列で上書き。
fn write_rows(c: &mut KvCache, shape: &Shape, layer: usize, start: usize, count: usize, tag: u64) {
    let (k, v) = c.kv_bufs(layer, 0);
    for r in start..start + count {
        for d in 0..shape.kv_dim {
            let i = r * shape.kv_dim + d;
            k[i] = f32::from_bits(k_bits(tag, layer, i));
            v[i] = f32::from_bits(v_bits(tag, layer, i));
        }
    }
}

#[test]
fn plain_cache_mid_prefix_rollback_leaves_no_stale_tail() {
    let shape = plain();
    let n = 17usize;
    let mid = 5usize;
    let dir = tmpdir("rollback");
    let prompt = prompt_of(n);
    let src = make_cache(&shape, n, 0x77);
    let path = save(&src, n, &dir, FP, &prompt, 0).unwrap();

    let mut reused = make_cache(&shape, 0, 0);
    load(&mut reused, &path, FP, &prompt).unwrap();
    assert_eq!(reused.len(), n);

    // mid-prefix へ巻き戻す
    reused.truncate(mid);
    assert_eq!(reused.len(), mid, "mid-prefix へ巻き戻せない");
    // 先頭 mid 行は保持される
    let (src_k, src_v) = kv_bits_all(&src, n);
    let (rk, rv) = kv_bits_all(&reused, mid);
    assert_eq!(
        rk,
        src_k
            .iter()
            .map(|l| l[..mid * shape.kv_dim].to_vec())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        rv,
        src_v
            .iter()
            .map(|l| l[..mid * shape.kv_dim].to_vec())
            .collect::<Vec<_>>()
    );

    // 末尾 (mid..n) を新しいビット列で書き直して再拡張
    for layer in 0..shape.n_layers {
        write_rows(&mut reused, &shape, layer, mid, n - mid, 0xBEEF);
    }
    reused.advance(n - mid);
    assert_eq!(reused.len(), n);

    // 参照: 先頭 mid 行は元のまま、末尾は新規に書いた「新品」キャッシュ
    let mut fresh = make_cache(&shape, mid, 0x77);
    for layer in 0..shape.n_layers {
        // fresh は 0..mid が元のビット列 (seed 0x77) で埋まっている
        let _ = layer;
    }
    // fresh を n まで広げ、mid..n を同じ新ビット列で書く
    let first = shape.first_kv_layer();
    let _ = fresh.kv_bufs(first, n);
    fresh.advance(n - mid);
    for layer in 0..shape.n_layers {
        write_rows(&mut fresh, &shape, layer, mid, n - mid, 0xBEEF);
    }

    assert_eq!(
        kv_bits_all(&reused, n),
        kv_bits_all(&fresh, n),
        "ロールバック→再拡張が新品構築と一致しない (古い末尾が影響している)"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn plain_cache_rollback_to_zero_and_rebuild() {
    let shape = plain();
    let n = 9usize;
    let dir = tmpdir("rollback_zero");
    let prompt = prompt_of(n);
    let src = make_cache(&shape, n, 0x33);
    let path = save(&src, n, &dir, FP, &prompt, 0).unwrap();

    let mut c = make_cache(&shape, 0, 0);
    load(&mut c, &path, FP, &prompt).unwrap();
    c.truncate(0);
    assert_eq!(c.len(), 0, "0 へ巻き戻せない");
    let (k, _v) = c.snapshot(0);
    assert!(k.iter().all(|r| r.is_empty()), "truncate(0) 後に行が残った");

    // 0 から新しい内容で作り直す
    let first = shape.first_kv_layer();
    let _ = c.kv_bufs(first, n);
    for layer in 0..shape.n_layers {
        write_rows(&mut c, &shape, layer, 0, n, 0xCAFE);
    }
    c.advance(n);

    let mut fresh = make_cache(&shape, 0, 0);
    let _ = fresh.kv_bufs(first, n);
    for layer in 0..shape.n_layers {
        write_rows(&mut fresh, &shape, layer, 0, n, 0xCAFE);
    }
    fresh.advance(n);

    assert_eq!(
        kv_bits_all(&c, n),
        kv_bits_all(&fresh, n),
        "0 からの再構築が新品と一致しない"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn hybrid_cache_position_rewind_is_rejected_and_state_unchanged() {
    let shape = hybrid();
    let mut c = make_cache(&shape, 8, 0x11);
    let before_kv = kv_bits_all(&c, 8);
    let before_gdn = gdn_bits_all(&c);
    assert!(
        c.try_truncate(3).is_err(),
        "GDN スロット付きキャッシュの位置巻き戻しが拒否されない"
    );
    assert_eq!(c.len(), 8, "拒否時に系列長が変わった");
    assert_eq!(kv_bits_all(&c, 8), before_kv, "拒否時に KV が変わった");
    assert_eq!(gdn_bits_all(&c), before_gdn, "拒否時に GDN 状態が変わった");
    // 同じ長さは no-op として許す
    assert!(c.try_truncate(8).is_ok());
    assert_eq!(c.len(), 8);
}

// ---------------------------------------------------------------------------
// 3. 破損ブロブ: 全境界の切り詰め / 全バイト反転
// ---------------------------------------------------------------------------

fn small_hybrid_blob() -> Vec<u8> {
    let shape = Shape {
        n_layers: 3,
        kv_dim: 2,
        max_len: 64,
        gdn: vec![(0, 2, 3)],
    };
    let len = 4usize;
    let c = make_cache(&shape, len, 0x5a);
    encode(&c, len, FP, &prompt_of(len)).unwrap()
}

fn fresh_dst() -> KvCache {
    // 検証失敗時に書き換わらないことを見るための復元先。
    // GDN スロットは attach 直後 (全ゼロ) のまま。
    let mut c = KvCache::new(3, 2, 64);
    c.attach_gdn_slot(0, 2, 3);
    c
}

fn assert_untouched(c: &KvCache) {
    assert_eq!(c.len(), 0, "失敗した load が系列長を変えた");
    assert_eq!(c.capacity(), 0, "失敗した load が容量を確保した");
    let gdn_zero = c.gdn_snapshot().iter().all(|o| match o {
        None => true,
        Some((a, b)) => a.iter().all(|x| x.to_bits() == 0) && b.iter().all(|x| x.to_bits() == 0),
    });
    assert!(gdn_zero, "失敗した load が GDN 状態を変えた");
}

#[test]
fn truncated_at_every_boundary_errors_without_mutation() {
    let blob = small_hybrid_blob();
    let dir = tmpdir("trunc_all");
    let path = dir.join("blob.kvsnap");
    let mut dst = fresh_dst();
    let prompt = prompt_of(4);
    for cut in 0..blob.len() {
        std::fs::write(&path, &blob[..cut]).unwrap();
        let r = load(&mut dst, &path, FP, &prompt);
        assert!(
            r.is_err(),
            "cut={cut}/{}: 切り詰めたブロブが受理された",
            blob.len()
        );
        assert_untouched(&dst);
    }
    // 念のためヘッダ境界そのものも明示 (0/1/7/8/9/12/16/32/64/71/72/73)
    for cut in [0usize, 1, 7, 8, 9, 12, 16, 32, 64, 71, 72, 73] {
        if cut >= blob.len() {
            continue;
        }
        std::fs::write(&path, &blob[..cut]).unwrap();
        assert!(
            load(&mut dst, &path, FP, &prompt).is_err(),
            "境界 cut={cut}"
        );
        assert_untouched(&dst);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn single_byte_flip_fuzz_always_errors_without_mutation() {
    let blob = small_hybrid_blob();
    let dir = tmpdir("flip_all");
    let path = dir.join("blob.kvsnap");
    let mut dst = fresh_dst();
    let prompt = prompt_of(4);
    for pos in 0..blob.len() {
        let mut b = blob.clone();
        b[pos] ^= 0xFF;
        std::fs::write(&path, &b).unwrap();
        let r = load(&mut dst, &path, FP, &prompt);
        assert!(
            r.is_err(),
            "pos={pos}/{}: 1 バイト反転が受理された",
            blob.len()
        );
        assert_untouched(&dst);
    }
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 4. checksum を正しく付け直した詐称ヘッダ (小さい割り当てで Err)
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &x in bytes {
        h ^= x as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// ヘッダの全フィールドを明示できるビルダ。payload_len / checksum は
/// `None` なら実体から計算する (詐称ヘッダでも checksum を合わせられる)。
struct Blob {
    magic: [u8; 8],
    version: u32,
    header_len: u32,
    model_fp: u64,
    prompt_hash: u64,
    n_tokens: u64,
    n_layers: u32,
    kv_dim: u32,
    gdn_layers: u32,
    reserved: u32,
    payload_len: Option<u64>,
    checksum: Option<u64>,
}

impl Blob {
    fn sane() -> Self {
        Blob {
            magic: MAGIC,
            version: VERSION,
            header_len: HEADER_LEN as u32,
            model_fp: FP,
            prompt_hash: prompt_hash(&prompt_of(4)),
            n_tokens: 1,
            n_layers: 1,
            kv_dim: 1,
            gdn_layers: 0,
            reserved: 0,
            payload_len: None,
            checksum: None,
        }
    }

    fn bytes(&self, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
        out.extend_from_slice(&self.magic);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.header_len.to_le_bytes());
        out.extend_from_slice(&self.model_fp.to_le_bytes());
        out.extend_from_slice(&self.prompt_hash.to_le_bytes());
        out.extend_from_slice(&self.n_tokens.to_le_bytes());
        out.extend_from_slice(&self.n_layers.to_le_bytes());
        out.extend_from_slice(&self.kv_dim.to_le_bytes());
        out.extend_from_slice(&self.gdn_layers.to_le_bytes());
        out.extend_from_slice(&self.reserved.to_le_bytes());
        let plen = self.payload_len.unwrap_or(payload.len() as u64);
        out.extend_from_slice(&plen.to_le_bytes());
        let sum = self.checksum.unwrap_or_else(|| fnv(payload));
        out.extend_from_slice(&sum.to_le_bytes());
        assert_eq!(out.len(), HEADER_LEN);
        out.extend_from_slice(payload);
        out
    }
}

fn load_blob(h: &Blob, payload: &[u8]) -> Result<(), SnapshotError> {
    let dir = tmpdir("crafted");
    let path = dir.join("b.kvsnap");
    std::fs::write(&path, h.bytes(payload)).unwrap();
    let mut dst = fresh_dst();
    let r = load(&mut dst, &path, FP, &prompt_of(4));
    // 失敗した場合はキャッシュが無変更であることも同時に検査
    if r.is_err() {
        assert_untouched(&dst);
    }
    std::fs::remove_dir_all(&dir).ok();
    r.map(|_| ())
}

#[test]
fn absurd_dimension_claims_error_with_bounded_memory() {
    let tag_kv = 1u32.to_le_bytes();
    let tag_gdn = 2u32.to_le_bytes();

    // (説明, ヘッダ, ペイロード)
    let mut cases: Vec<(&str, Blob, Vec<u8>)> = Vec::new();

    // n_layers = u32::MAX (payload が短い → Truncated)
    {
        let mut h = Blob::sane();
        h.n_layers = u32::MAX;
        cases.push(("n_layers=u32::MAX", h, tag_kv.to_vec()));
    }
    // n_tokens = u64::MAX (kv_elems が溢れる → ShapeMismatch)
    {
        let mut h = Blob::sane();
        h.n_tokens = u64::MAX;
        cases.push(("n_tokens=u64::MAX", h, tag_kv.to_vec()));
    }
    // n_tokens = usize::MAX
    {
        let mut h = Blob::sane();
        h.n_tokens = usize::MAX as u64;
        cases.push(("n_tokens=usize::MAX", h, tag_kv.to_vec()));
    }
    // kv_dim = u32::MAX (f32s のバイト数計算で溢れる/短い → Truncated)
    {
        let mut h = Blob::sane();
        h.kv_dim = u32::MAX;
        cases.push(("kv_dim=u32::MAX", h, tag_kv.to_vec()));
    }
    // n_tokens = u64::MAX/4, kv_dim=1 → n*4 が溢れる
    {
        let mut h = Blob::sane();
        h.n_tokens = u64::MAX / 4;
        cases.push(("n_tokens=u64::MAX/4", h, tag_kv.to_vec()));
    }
    // GDN conv_len = u64::MAX
    {
        let mut h = Blob::sane();
        h.gdn_layers = 1;
        let mut p = tag_gdn.to_vec();
        p.extend_from_slice(&u64::MAX.to_le_bytes());
        cases.push(("gdn conv_len=u64::MAX", h, p));
    }
    // GDN conv_len = u64::MAX/8 (バイト数は溢れないが巨大 → 短い → Truncated)
    {
        let mut h = Blob::sane();
        h.gdn_layers = 1;
        let mut p = tag_gdn.to_vec();
        p.extend_from_slice(&(u64::MAX / 8).to_le_bytes());
        cases.push(("gdn conv_len=u64::MAX/8", h, p));
    }
    // GDN ssm_len 詐称 (conv は正常、ssm が巨大)
    {
        let mut h = Blob::sane();
        h.gdn_layers = 1;
        let mut p = tag_gdn.to_vec();
        p.extend_from_slice(&1u64.to_le_bytes()); // conv_len = 1
        p.extend_from_slice(&0u32.to_le_bytes()); // conv の f32 1 個
        p.extend_from_slice(&u64::MAX.to_le_bytes()); // ssm_len = u64::MAX
        cases.push(("gdn ssm_len=u64::MAX", h, p));
    }

    for (name, h, payload) in cases {
        let r = load_blob(&h, &payload);
        assert!(r.is_err(), "{name}: 詐称ヘッダが受理された");
    }
}

#[test]
fn structurally_invalid_blobs_error() {
    let tag0 = 0u32.to_le_bytes();
    let tag_kv = 1u32.to_le_bytes();

    // magic
    {
        let mut h = Blob::sane();
        h.magic = *b"XNKVSNAP";
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::BadMagic(_))
        ));
    }
    // version
    {
        let mut h = Blob::sane();
        h.version = VERSION + 1;
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::UnsupportedVersion(_))
        ));
    }
    // header_len
    {
        let mut h = Blob::sane();
        h.header_len = 999;
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::ShapeMismatch(_))
        ));
    }
    // reserved != 0
    {
        let mut h = Blob::sane();
        h.reserved = 1;
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::ShapeMismatch(_))
        ));
    }
    // kv_dim = 0
    {
        let mut h = Blob::sane();
        h.kv_dim = 0;
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::ShapeMismatch(_))
        ));
    }
    // gdn_layers > n_layers
    {
        let mut h = Blob::sane();
        h.n_layers = 1;
        h.gdn_layers = 2;
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::ShapeMismatch(_))
        ));
    }
    // declared gdn_layers=1 but no GDN tag
    {
        let mut h = Blob::sane();
        h.gdn_layers = 1;
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::ShapeMismatch(_))
        ));
    }
    // unknown tag bits
    {
        let h = Blob::sane();
        assert!(matches!(
            load_blob(&h, &4u32.to_le_bytes()),
            Err(SnapshotError::ShapeMismatch(_))
        ));
    }
    // KV + GDN both set
    {
        let mut h = Blob::sane();
        h.gdn_layers = 1;
        assert!(matches!(
            load_blob(&h, &3u32.to_le_bytes()),
            Err(SnapshotError::ShapeMismatch(_))
        ));
    }
    // n_tokens = 0 with a KV layer
    {
        let mut h = Blob::sane();
        h.n_tokens = 0;
        assert!(matches!(
            load_blob(&h, &tag_kv),
            Err(SnapshotError::ShapeMismatch(_))
        ));
    }
    // GDN conv_len says 3 but only 2 f32 present
    {
        let mut h = Blob::sane();
        h.gdn_layers = 1;
        let mut p = 2u32.to_le_bytes().to_vec();
        p.extend_from_slice(&3u64.to_le_bytes());
        p.extend_from_slice(&[0u8; 8]); // 2 個ぶんしかない
        assert!(matches!(
            load_blob(&h, &p),
            Err(SnapshotError::Truncated { .. })
        ));
    }
    // payload_len 詐称 (実体より大きい)
    {
        let mut h = Blob::sane();
        h.payload_len = Some(999);
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::LengthMismatch { .. })
        ));
    }
    // checksum 詐称
    {
        let mut h = Blob::sane();
        h.checksum = Some(0x1234_5678);
        assert!(matches!(
            load_blob(&h, &tag0),
            Err(SnapshotError::BadChecksum { .. })
        ));
    }
}

/// 正しい checksum を持つが本体が tag だけで、宣言 n_tokens/n_layers が
/// 実際のキャッシュと食い違うブロブは、decode を通過しても load が Err。
#[test]
fn well_formed_but_mismatched_blob_is_rejected_without_mutation() {
    // n_layers=1, KV tag, 1 トークン 1 次元 (decode は通る)
    let mut h = Blob::sane();
    h.model_fp = FP;
    h.prompt_hash = prompt_hash(&prompt_of(4));
    h.n_tokens = 4;
    h.n_layers = 3; // 復元先は 3 層だが tag は 1 個しかない → Truncated
    let payload = 1u32.to_le_bytes().to_vec();
    assert!(load_blob(&h, &payload).is_err());
}
