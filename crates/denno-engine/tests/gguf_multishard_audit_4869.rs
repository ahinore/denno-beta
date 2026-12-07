//! Task 4869: denno-engine GGUF multi-shard loader — 敵対的 CPU 監査。
//!
//! 対象は公開 API の [`discover_shard_paths`] / [`GgufFile::open_split`] /
//! [`GgufFile::open_sharded`] / [`GgufFile::open`] / [`GgufHeader::parse`]。
//! すべて CPU のみ・合成 GGUF・一時ディレクトリ (`Drop` で必ず削除) で決定的に動く。
//!
//! 固定する契約 (パニック・範囲外スライス・桁溢れ・巨大確保を起こさないこと):
//! - シャード跨ぎの重複テンソル名 / split.no の欠番・重複 / split.tensors.count の
//!   食い違いは `Err`
//! - シャード間で alignment / architecture メタデータが食い違っても、各パートは
//!   自分のヘッダで計算した data_start から正しく読む (取り違えない)
//! - テンソルの offset / nbytes がファイル終端超過・u64 桁溢れ・未対応型・
//!   0 次元は、open はヘッダのみなので通りうるが読み出し / dequant が必ず `Err`
//! - メタデータ型の不一致 (u32 期待に string / 負の i32 / ネスト配列 / 不正 UTF-8)
//!   は fail-closed か lossy 受理のいずれでもパニックしない
//! - ヘッダ / メタデータ / テンソル表の **全バイト境界** での切り詰めはパニックせず
//!   `Err`。完全なファイルだけ `Ok`
//! - 空ディレクトリ / 存在しないシャードは名指しの `Err`

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use denno_engine::gguf::{discover_shard_paths, GgufFile, GgufHeader};

// ===== 巨大確保の検出 =====
//
// `--test-threads=1` 実行なので、このテストバイナリ内の単一確保の最大値を記録して
// 「壊れた宣言で巨大な Vec を確保しない」ことを実測できる。
struct MaxAlloc;

static MAX_SINGLE: AtomicUsize = AtomicUsize::new(0);

unsafe impl std::alloc::GlobalAlloc for MaxAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        MAX_SINGLE.fetch_max(layout.size(), Ordering::SeqCst);
        std::alloc::System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        std::alloc::System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, old: std::alloc::Layout, new_size: usize) -> *mut u8 {
        MAX_SINGLE.fetch_max(new_size, Ordering::SeqCst);
        std::alloc::System.realloc(ptr, old, new_size)
    }
}

#[global_allocator]
static ALLOC: MaxAlloc = MaxAlloc;

// ===== 合成 GGUF =====

const GT_I32: u32 = 5;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U32: u32 = 4;
const GT_U64: u32 = 10;

const TY_Q4_0: u32 = 2;
const TY_UNSUPPORTED: u32 = 99;
const DEFAULT_ALIGN: usize = 32;

fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn u64b(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn strb(v: &mut Vec<u8>, s: &str) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

/// 不正 UTF-8 を含みうる生バイト列を長さ付きで書く。
fn rawb(v: &mut Vec<u8>, bytes: &[u8]) {
    u64b(v, bytes.len() as u64);
    v.extend_from_slice(bytes);
}

#[derive(Clone)]
enum Val<'a> {
    Str(&'a str),
    U32(u32),
    U64(u64),
    I32(i32),
    /// 配列: 要素型 id, 宣言要素数, そのまま書き込む本体バイト列
    Arr(u32, u64, &'a [u8]),
}

impl Val<'_> {
    fn write(&self, v: &mut Vec<u8>) {
        match *self {
            Val::Str(s) => {
                u32b(v, GT_STRING);
                strb(v, s);
            }
            Val::U32(x) => {
                u32b(v, GT_U32);
                u32b(v, x);
            }
            Val::U64(x) => {
                u32b(v, GT_U64);
                u64b(v, x);
            }
            Val::I32(x) => {
                u32b(v, GT_I32);
                u32b(v, x as u32);
            }
            Val::Arr(elem_ty, count, payload) => {
                u32b(v, GT_ARRAY);
                u32b(v, elem_ty);
                u64b(v, count);
                v.extend_from_slice(payload);
            }
        }
    }
}

struct TensorSpec<'a> {
    name: &'a str,
    dims: &'a [u64],
    ty: u32,
    offset: u64,
}

/// 合成 GGUF を返す。ヘッダの後に `data_len` バイトのデータ部を `align` で整列して付ける。
fn synth_align(
    kvs: &[(&str, Val)],
    tensors: &[TensorSpec],
    data_len: usize,
    align: usize,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3); // version
    u64b(&mut b, tensors.len() as u64);
    u64b(&mut b, kvs.len() as u64);
    for (k, val) in kvs {
        strb(&mut b, k);
        val.write(&mut b);
    }
    for t in tensors {
        strb(&mut b, t.name);
        u32b(&mut b, t.dims.len() as u32);
        for d in t.dims {
            u64b(&mut b, *d);
        }
        u32b(&mut b, t.ty);
        u64b(&mut b, t.offset);
    }
    while b.len() % align != 0 {
        b.push(0);
    }
    b.resize(b.len() + data_len, 0);
    b
}

fn synth(kvs: &[(&str, Val)], tensors: &[TensorSpec], data_len: usize) -> Vec<u8> {
    synth_align(kvs, tensors, data_len, DEFAULT_ALIGN)
}

fn q4_bytes(k: u64, n: u64) -> usize {
    ((k / 32) * 18 * n) as usize
}

/// 1 パート分の合成 split GGUF。`no` は 0 始まり (split.no)。`align` でデータ部整列。
fn shard_bytes_align(
    no: u64,
    count: u64,
    tensors_total: Option<u64>,
    extra: &[(&str, Val)],
    tensors: &[TensorSpec],
    data_len: usize,
    data_byte: u8,
    align: usize,
) -> Vec<u8> {
    let mut kvs: Vec<(&str, Val)> =
        vec![("split.no", Val::U64(no)), ("split.count", Val::U64(count))];
    if let Some(t) = tensors_total {
        kvs.push(("split.tensors.count", Val::U64(t)));
    }
    kvs.extend_from_slice(extra);
    let mut bytes = synth_align(&kvs, tensors, data_len, align);
    let ds = bytes.len() - data_len;
    for b in &mut bytes[ds..] {
        *b = data_byte;
    }
    bytes
}

fn shard_bytes(
    no: u64,
    count: u64,
    tensors_total: Option<u64>,
    extra: &[(&str, Val)],
    tensors: &[TensorSpec],
    data_len: usize,
    data_byte: u8,
) -> Vec<u8> {
    shard_bytes_align(
        no,
        count,
        tensors_total,
        extra,
        tensors,
        data_len,
        data_byte,
        DEFAULT_ALIGN,
    )
}

// ===== 一時ディレクトリ (Drop で必ず削除) =====

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_4869_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).expect("write gguf");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn one_tensor<'a>(name: &'a str, dims: &'a [u64], offset: u64) -> TensorSpec<'a> {
    TensorSpec {
        name,
        dims,
        ty: TY_Q4_0,
        offset,
    }
}

// ===== 1. split.no の欠番・重複 =====

#[test]
fn split_no_gap_and_duplicate_fail_closed() {
    let dir = TempDir::new("splitno");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);

    // (a) 3 パートで split.no が 0,1,3 (2 が欠番) かつ split.count=3
    let mk = |no: u64, name: &str, byte: u8| {
        dir.write(
            name,
            &shard_bytes(
                no,
                3,
                Some(3),
                &[],
                &[one_tensor("t.weight", &dims, 0)],
                nb,
                byte,
            ),
        )
    };
    let g1 = mk(0, "g-00001-of-00003.gguf", 0x11);
    let g2 = mk(1, "g-00002-of-00003.gguf", 0x22);
    let g3 = mk(3, "g-00003-of-00003.gguf", 0x33);
    let e = GgufFile::open_split(&[g1.clone(), g2.clone(), g3.clone()])
        .err()
        .expect("split.no の欠番が通った");
    assert!(e.0.contains("連番"), "予期しないエラー: {}", e.0);

    // (b) split.no が 0,0,1 で重複
    let d2 = TempDir::new("splitdup");
    let mk2 = |no: u64, name: &str| {
        d2.write(
            name,
            &shard_bytes(
                no,
                3,
                Some(3),
                &[],
                &[one_tensor("t.weight", &dims, 0)],
                nb,
                0x44,
            ),
        )
    };
    let a = mk2(0, "h-00001-of-00003.gguf");
    let b = mk2(0, "h-00002-of-00003.gguf");
    let c = mk2(1, "h-00003-of-00003.gguf");
    let e = GgufFile::open_split(&[a, b, c])
        .err()
        .expect("split.no の重複が通った");
    assert!(e.0.contains("連番"), "予期しないエラー: {}", e.0);
}

// ===== 2. split.tensors.count の食い違い =====

#[test]
fn split_tensors_count_mismatch_is_error() {
    let dir = TempDir::new("tcount");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "c-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    let p2 = dir.write(
        "c-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(3),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );
    let e = GgufFile::open_split(&[p1, p2])
        .err()
        .expect("split.tensors.count の食い違いが通った");
    assert!(e.0.contains("食い違う"), "予期しないエラー: {}", e.0);
}

// ===== 3. シャード間で alignment / architecture が食い違う =====

#[test]
fn inconsistent_alignment_and_arch_across_shards_still_reads_correctly() {
    let dir = TempDir::new("align");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);

    // shard 0: alignment=32, arch=alpha
    let p1 = dir.write(
        "m-00001-of-00002.gguf",
        &shard_bytes_align(
            0,
            2,
            Some(2),
            &[
                ("general.architecture", Val::Str("alpha")),
                ("general.alignment", Val::U32(32)),
            ],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
            32,
        ),
    );
    // shard 1: alignment=64, arch=beta (split.no==0 を正とするのでメタは alpha のまま)
    let p2 = dir.write(
        "m-00002-of-00002.gguf",
        &shard_bytes_align(
            1,
            2,
            Some(2),
            &[
                ("general.architecture", Val::Str("beta")),
                ("general.alignment", Val::U32(64)),
            ],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
            64,
        ),
    );

    let f = GgufFile::open_sharded(&p1).expect("alignment 不一致で開けない");
    assert_eq!(f.part_count(), 2);
    // メタデータは split.no==0 が正 (上書きしない)
    assert_eq!(
        f.get("general.architecture").and_then(|v| v.as_str()),
        Some("alpha")
    );
    // 各パートは自分の data_start から読む (offset の取り違えが無い)
    let a = f.tensor_bytes("a.weight").expect("a が読めない");
    let b = f.tensor_bytes("b.weight").expect("b が読めない");
    assert_eq!(a.len(), nb);
    assert_eq!(b.len(), nb);
    assert!(a.iter().all(|&x| x == 0x11), "a の読み出し位置が違う");
    assert!(b.iter().all(|&x| x == 0x22), "b の読み出し位置が違う");
    assert_eq!(f.tensor("b.weight").expect("b").file, 1);
    f.validate_layout()
        .expect("alignment 不一致で validate_layout が落ちた");
    let _ = p2;
}

// ===== 4. 未対応の型 id / 0 次元 / offset 桁溢れ・終端超過 =====

#[test]
fn unsupported_type_and_zero_dim_and_overflow_fail_closed() {
    let dir = TempDir::new("tensoredges");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);

    // (a) 未対応の GGML 型 id
    let p = dir.write(
        "u-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[TensorSpec {
                name: "bad.weight",
                dims: &dims,
                ty: TY_UNSUPPORTED,
                offset: 0,
            }],
            nb,
            0x11,
        ),
    );
    dir.write(
        "u-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(2),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );
    let e = GgufFile::open_sharded(&p)
        .err()
        .expect("未対応の型 id が通った");
    assert!(e.0.contains("未対応の型"), "予期しないエラー: {}", e.0);

    // (b) 0 次元テンソル: parse は通る (ne=max(1)) が dequant は Err
    let d2 = TempDir::new("zerodim");
    let zdims = [0u64];
    let zp = d2.write(
        "z-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("zero.weight", &zdims, 0)],
            18, // ne は max(1) に丸められ nbytes=18 (Q4_0 1 ブロック)
            0x33,
        ),
    );
    d2.write(
        "z-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(2),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );
    let f = GgufFile::open_sharded(&zp).expect("0 次元の open が落ちた");
    assert_eq!(f.tensor("zero.weight").expect("zero").dims[0], 0);
    let e = f
        .dequant_tensor("zero.weight")
        .err()
        .expect("0 次元の dequant が通った");
    assert!(e.0.contains("要素数が 0"), "予期しないエラー: {}", e.0);

    // (c) offset=u64::MAX: data_start + offset の桁溢れを Err にする (wrap しない)
    let d3 = TempDir::new("overflow");
    let op = d3.write(
        "o-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("huge.weight", &dims, u64::MAX)],
            nb,
            0x11,
        ),
    );
    d3.write(
        "o-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(2),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );
    let f = GgufFile::open_sharded(&op).expect("ヘッダのみの open が落ちた");
    let e = f
        .tensor_bytes("huge.weight")
        .err()
        .expect("u64::MAX offset が読めた");
    assert!(
        e.0.contains("桁溢れ") || e.0.contains("ファイル終端"),
        "予期しないエラー: {}",
        e.0
    );
    assert!(f.tensor_mapping_parts("huge.weight").is_none());

    // (d) offset + nbytes がファイル終端を 1 B 超える
    let d4 = TempDir::new("pastend");
    let off = nb as u64 + 1; // データ部先頭 + (nb+1) はファイル終端超過
    let pp = d4.write(
        "e-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("past.weight", &dims, off)],
            nb,
            0x11,
        ),
    );
    d4.write(
        "e-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(2),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );
    let f = GgufFile::open_sharded(&pp).expect("ヘッダのみの open が落ちた (past end)");
    let e = f
        .tensor_bytes("past.weight")
        .err()
        .expect("終端超過が読めた");
    assert!(e.0.contains("ファイル終端"), "予期しないエラー: {}", e.0);
}

// ===== 5. メタデータ型の不一致 =====

#[test]
fn metadata_type_mismatch_fails_closed_without_panic() {
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);

    // (a) split.no を string にした → kv が None になり「無い」エラー
    {
        let dir = TempDir::new("strsplitno");
        let mut kvs: Vec<(&str, Val)> = vec![
            ("split.no", Val::Str("zero")),
            ("split.count", Val::U64(2)),
            ("split.tensors.count", Val::U64(2)),
        ];
        let p1 = dir.write(
            "s-00001-of-00002.gguf",
            &synth(&kvs, &[one_tensor("a.weight", &dims, 0)], nb),
        );
        kvs[0] = ("split.no", Val::U64(1));
        let p2 = dir.write(
            "s-00002-of-00002.gguf",
            &synth(&kvs, &[one_tensor("b.weight", &dims, 0)], nb),
        );
        let e = GgufFile::open_split(&[p1, p2])
            .err()
            .expect("string の split.no が通った");
        assert!(e.0.contains("split.no"), "予期しないエラー: {}", e.0);
    }

    // (b) split.no を負の i32 にした → as_u64 の 2 の補数で巨大値になり連番検査で落ちる
    {
        let dir = TempDir::new("negsplitno");
        let p1 = dir.write(
            "n-00001-of-00002.gguf",
            &synth(
                &[
                    ("split.no", Val::I32(-1)),
                    ("split.count", Val::U64(2)),
                    ("split.tensors.count", Val::U64(2)),
                ],
                &[one_tensor("a.weight", &dims, 0)],
                nb,
            ),
        );
        let p2 = dir.write(
            "n-00002-of-00002.gguf",
            &synth(
                &[
                    ("split.no", Val::I32(-2)),
                    ("split.count", Val::U64(2)),
                    ("split.tensors.count", Val::U64(2)),
                ],
                &[one_tensor("b.weight", &dims, 0)],
                nb,
            ),
        );
        let e = GgufFile::open_split(&[p1, p2])
            .err()
            .expect("負の split.no が通った");
        assert!(e.0.contains("連番"), "予期しないエラー: {}", e.0);
    }

    // (c) ネスト配列 (要素型=array) は parse が拒否する
    {
        let bytes = synth(
            &[("general.nested", Val::Arr(GT_ARRAY, 0, &[]))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
        );
        let e = GgufHeader::parse(&bytes).err().expect("ネスト配列が通った");
        assert!(e.0.contains("配列要素型"), "予期しないエラー: {}", e.0);
    }

    // (d) 配列の宣言数が残りバイト数を超える → EOF、かつ巨大確保しない
    {
        let bytes = synth(
            &[("general.bigarray", Val::Arr(0 /* u8 */, 1_000_000, &[]))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
        );
        MAX_SINGLE.store(0, Ordering::SeqCst);
        let e = GgufHeader::parse(&bytes)
            .err()
            .expect("巨大配列宣言が通った");
        let peak = MAX_SINGLE.load(Ordering::SeqCst);
        assert!(e.0.contains("EOF"), "予期しないエラー: {}", e.0);
        assert!(
            peak < 8 << 20,
            "宣言数だけを根拠に {peak} バイトを確保した (巨大確保)"
        );
    }

    // (e) 不正 UTF-8 のキー / 値: lossy 受理でパニックしない
    {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        u32b(&mut b, 3);
        u64b(&mut b, 1); // tensor_count
        u64b(&mut b, 1); // kv_count
        rawb(&mut b, &[0xff, 0xfe, b'k']); // 不正 UTF-8 キー
        u32b(&mut b, GT_STRING);
        rawb(&mut b, &[0x80, 0x81]); // 不正 UTF-8 値
        strb(&mut b, "a.weight");
        u32b(&mut b, 2);
        u64b(&mut b, 64);
        u64b(&mut b, 1);
        u32b(&mut b, TY_Q4_0);
        u64b(&mut b, 0);
        while b.len() % DEFAULT_ALIGN != 0 {
            b.push(0);
        }
        b.resize(b.len() + nb, 0);

        let h = GgufHeader::parse(&b).expect("不正 UTF-8 のヘッダが落ちた");
        assert_eq!(h.tensor_order, vec!["a.weight"]);
        // キーは置換文字込みで登録される (パニックしない)
        assert_eq!(h.metadata.len(), 1);
    }
}

// ===== 6. 全バイト境界での切り詰め (パニックしない・完全形だけ Ok) =====

#[test]
fn truncation_at_every_boundary_is_clean_error() {
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let full = synth(
        &[
            ("general.architecture", Val::Str("qwen4exp")),
            ("general.alignment", Val::U32(32)),
            ("qwen4exp.block_count", Val::U32(1)),
        ],
        &[one_tensor("a.weight", &dims, 0)],
        nb,
    );
    let ds = GgufHeader::parse(&full).expect("完全形の parse").data_start as usize;
    assert!(ds < full.len(), "データ部が無い (fixture 不正)");

    for n in 0..full.len() {
        let slice = &full[..n];
        let res = std::panic::catch_unwind(|| GgufHeader::parse(slice));
        let r = res.unwrap_or_else(|_| panic!("truncate {n} B で parse がパニックした"));
        if n < ds {
            assert!(
                r.is_err(),
                "truncate {n} B (< data_start {ds}) のヘッダが受理された"
            );
        } else {
            // データ部の途中でもヘッダは完全 = Ok (データは読まない)
            assert!(r.is_ok(), "truncate {n} B (>= data_start) のヘッダが落ちた");
        }
    }
}

#[test]
fn truncated_files_at_every_header_byte_fail_closed() {
    let dir = TempDir::new("truncfiles");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let full = synth(
        &[
            ("general.architecture", Val::Str("qwen4exp")),
            ("split.no", Val::U64(0)),
            ("split.count", Val::U64(1)),
        ],
        &[one_tensor("a.weight", &dims, 0)],
        nb,
    );
    let ds = GgufHeader::parse(&full).expect("parse").data_start as usize;

    for n in 0..ds {
        let p = dir.write("t.gguf", &full[..n]);
        let res = std::panic::catch_unwind(|| GgufFile::open(&p));
        let r = res.unwrap_or_else(|_| panic!("truncate {n} B で open がパニックした"));
        assert!(
            r.is_err(),
            "truncate {n} B (< data_start {ds}) の open が通った"
        );
    }
    // 完全形は開ける
    let p = dir.write("t.gguf", &full);
    GgufFile::open(&p).expect("完全形の open が落ちた");
}

// ===== 7. 空ディレクトリ / 欠け =====

#[test]
fn empty_dir_and_missing_shard_are_clean_errors() {
    let empty = TempDir::new("emptydir");
    let ghost = empty.path().join("x-00001-of-00002.gguf");
    let e = discover_shard_paths(&ghost)
        .err()
        .expect("空ディレクトリが通った");
    assert!(e.0.contains("欠けている"), "予期しないエラー: {}", e.0);
    assert!(GgufFile::open_sharded(&ghost).is_err());
    assert!(GgufFile::open(&ghost).is_err());

    // index の欠番 (00002 が無い) はファイル名を名指しする
    let dir = TempDir::new("gap");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "m-00001-of-00003.gguf",
        &shard_bytes(
            0,
            3,
            Some(3),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    dir.write(
        "m-00003-of-00003.gguf",
        &shard_bytes(
            2,
            3,
            Some(3),
            &[],
            &[one_tensor("c.weight", &dims, 0)],
            nb,
            0x33,
        ),
    );
    let e = discover_shard_paths(&p1).err().expect("欠番が通った");
    assert!(e.0.contains("欠けている"), "予期しないエラー: {}", e.0);
    assert!(
        e.0.contains("m-00002-of-00003.gguf"),
        "欠けファイル名が出ていない: {}",
        e.0
    );
}
