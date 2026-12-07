//! Task 4714: 単一ファイル GGUF ヘッダ (magic/version/件数/メタデータ/テンソル情報) の
//! 敵対的バイト列に対する fail-closed 監査。
//!
//! 対象は公開 API (`GgufHeader::parse` / `GgufFile::open`) のみ。合成バイト列だけで、
//! CPU のみ・外部モデル/ネットワークなし・決定的。task 4604 (マルチシャード探索) とは
//! 別に、1 ファイル内のバイナリ解析だけを見る。
//!
//! 固定する契約 (既存の実装/テストで確立済みのものは「既存契約」と明記):
//! 1. 不正 magic / 未対応 version (0,1,4,u32::MAX) は `Err`。
//! 2. 巨大な `tensor_count` / `metadata_kv_count` (u64::MAX, 10_000_000) は
//!    `Vec::with_capacity` より前に `EOF` で `Err` (確保量は入力長に比例)。
//! 3. 文字列長 / 配列要素数が EOF 超過・u64::MAX でも `Err`、ネスト配列・
//!    未知の要素型タグは要素数 0 でも `Err`。
//! 4. 不正 UTF-8 のキー/値は既存契約どおり置換文字への lossy 受理 (パニックしない)。
//!    重複メタデータキーは既存契約どおり決定的な後勝ち。
//!    NaN/Inf の浮動小数メタデータはビット列を保って受理 (構造的には正常)。
//! 5. テンソル: n_dims=0 / n_dims>4 / n_dims=u32::MAX、次元積・nbytes の u64
//!    桁溢れ、未知の `ggml_type` id、単一ファイル内の名前重複は `Err`。
//!    次元に 0 を含む形状は既存互換 (task 1979) で 1 要素に丸めて受理。
//! 6. 先頭からの全バイト切り詰めと決定論的変異 fuzz でパニック・確保爆発なし。

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufFile, GgufHeader, GgufValue};

// ===== 確保量の監視 (テストバイナリ内だけの global allocator) =====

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

fn measure_peak_growth(f: impl FnOnce()) -> usize {
    let base = CUR.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    f();
    PEAK.swap(base, Ordering::SeqCst).saturating_sub(base)
}

fn serial() -> MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

// ===== 一時ディレクトリ =====

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::AtomicU32;
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_4714_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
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

// ===== GGUF バイト列ビルダ =====

const MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
const ALIGN: usize = 32;

// メタデータ値型タグ (gguf.h enum gguf_type)
const GT_U8: u32 = 0;
const GT_F32: u32 = 6;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;
const GT_F64: u32 = 12;

// ggml type id (kquant::GgmlType::from_id)
const TY_F32: u32 = 0;

fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn u64b(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// GGUF 文字列 (u64 長 + 生バイト)。UTF-8 でないキー/値も作れるよう &[u8]。
fn strb(v: &mut Vec<u8>, s: &[u8]) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s);
}

/// ヘッダ先頭 (magic + version + 2 件数)。本文は呼び出し側が続けて積む。
fn head(version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut b = Vec::new();
    u32b(&mut b, MAGIC);
    u32b(&mut b, version);
    u64b(&mut b, tensor_count);
    u64b(&mut b, kv_count);
    b
}

fn kv_raw(key: &[u8], ty: u32, payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    strb(&mut b, key);
    u32b(&mut b, ty);
    b.extend_from_slice(payload);
    b
}

fn kv_u64(key: &[u8], v: u64) -> Vec<u8> {
    let mut p = Vec::new();
    u64b(&mut p, v);
    kv_raw(key, GT_U64, &p)
}

fn kv_str(key: &[u8], val: &[u8]) -> Vec<u8> {
    let mut p = Vec::new();
    strb(&mut p, val);
    kv_raw(key, GT_STRING, &p)
}

fn kv_f32(key: &[u8], bits: u32) -> Vec<u8> {
    kv_raw(key, GT_F32, &bits.to_le_bytes())
}

fn kv_f64(key: &[u8], bits: u64) -> Vec<u8> {
    kv_raw(key, GT_F64, &bits.to_le_bytes())
}

/// 配列 KV。`elems` は呼び出し側が用意した要素バイト列 (空でもよい)。
fn kv_array(key: &[u8], elem_ty: u32, count: u64, elems: &[u8]) -> Vec<u8> {
    let mut p = Vec::new();
    u32b(&mut p, elem_ty);
    u64b(&mut p, count);
    p.extend_from_slice(elems);
    kv_raw(key, GT_ARRAY, &p)
}

struct TensorSpec {
    name: Vec<u8>,
    /// 宣言する次元数。None なら `dims.len()`。
    n_dims: Option<u32>,
    dims: Vec<u64>,
    ty: u32,
    offset: u64,
}

impl TensorSpec {
    fn new(name: &[u8], dims: &[u64], ty: u32, offset: u64) -> Self {
        TensorSpec {
            name: name.to_vec(),
            n_dims: None,
            dims: dims.to_vec(),
            ty,
            offset,
        }
    }

    fn with_n_dims(mut self, n: u32) -> Self {
        self.n_dims = Some(n);
        self
    }
}

fn push_tensor(b: &mut Vec<u8>, t: &TensorSpec) {
    strb(b, &t.name);
    let nd = t.n_dims.unwrap_or(t.dims.len() as u32);
    u32b(b, nd);
    for d in &t.dims {
        u64b(b, *d);
    }
    u32b(b, t.ty);
    u64b(b, t.offset);
}

/// 完成した GGUF を組み立てる。テンソル表の後を 32 B に整列し、`data_len` の
/// データ部を足す (ヘッダ解析が `data_start <= len` を要求するため)。
fn build(version: u32, kvs: &[Vec<u8>], tensors: &[TensorSpec], data_len: usize) -> Vec<u8> {
    let mut b = head(version, tensors.len() as u64, kvs.len() as u64);
    for kv in kvs {
        b.extend_from_slice(kv);
    }
    for t in tensors {
        push_tensor(&mut b, t);
    }
    while b.len() % ALIGN != 0 {
        b.push(0);
    }
    b.resize(b.len() + data_len, 0);
    b
}

/// パニックを失敗として扱い、Err メッセージを返す。
fn parse_err(bytes: &[u8]) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(bytes))) {
        Ok(Ok(_)) => panic!("壊れたヘッダが parse で通ってしまった"),
        Ok(Err(e)) => e.0,
        Err(_) => panic!("parse がパニックした"),
    }
}

// ===========================================================================
// 1. magic / version
// ===========================================================================

#[test]
fn invalid_magic_is_rejected() {
    let _g = serial();
    let mut b = head(3, 0, 0);
    b[0] = b'X'; // "XGUF"
    let e = parse_err(&b);
    assert!(e.contains("magic"), "予期しないエラー: {e}");

    // 先頭 4 B の生値はエラー本文に載せない (鍵ファイル等の先頭バイト漏えい防止)。
    assert!(
        !e.contains("XGUF") && !e.contains("0x"),
        "magic の生値が漏れた: {e}"
    );

    // 4 B 未満は EOF。
    assert!(parse_err(b"GGU").contains("EOF"));
    assert!(parse_err(b"").contains("EOF"));
}

#[test]
fn unsupported_versions_are_rejected() {
    let _g = serial();
    for v in [0u32, 1, 4, u32::MAX] {
        let b = head(v, 0, 0);
        let e = parse_err(&b);
        assert!(
            e.contains("未対応") || e.contains("GGUF v"),
            "version={v}: {e}"
        );
    }
    // v2 / v3 は本文が空でも受理される (テンソル 0 個・KV 0 個)。
    for v in [2u32, 3] {
        let b = build(v, &[], &[], 0);
        let h = GgufHeader::parse(&b).unwrap_or_else(|e| panic!("v{v} が落ちた: {}", e.0));
        assert_eq!(h.version, v);
    }
}

// ===========================================================================
// 2. 巨大件数: 確保より前に Err
// ===========================================================================

#[test]
fn huge_kv_and_tensor_counts_rejected_before_allocation() {
    let _g = serial();
    let cases: [(u64, u64); 6] = [
        (0, u64::MAX),
        (0, 10_000_000),
        (0, 1 << 40),
        (u64::MAX, 0),
        (10_000_000, 0),
        (u64::MAX, u64::MAX),
    ];
    for (tensor_count, kv_count) in cases {
        let b = head(3, tensor_count, kv_count);
        let mut e = String::new();
        let growth = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(
            e.starts_with("EOF"),
            "tensor_count={tensor_count} kv_count={kv_count}: {e}"
        );
        assert!(
            growth < 64 * 1024,
            "tensor_count={tensor_count} kv_count={kv_count}: {growth} B 確保した"
        );
    }
}

// ===========================================================================
// 3. 文字列長 / 配列の宣言数 / ネスト配列 / 未知タグ
// ===========================================================================

#[test]
fn declared_string_length_beyond_eof_is_error() {
    let _g = serial();
    // u64::MAX 長
    let mut b = head(3, 0, 1);
    b.extend_from_slice(&kv_raw(b"s", GT_STRING, &u64::MAX.to_le_bytes()));
    let growth = measure_peak_growth(|| {
        let e = parse_err(&b);
        assert!(e.starts_with("EOF"), "u64::MAX 長: {e}");
    });
    assert!(growth < 64 * 1024, "{growth} B 確保した");

    // 宣言 1,000,000 B に対して実体 2 B
    let mut p = Vec::new();
    u64b(&mut p, 1_000_000);
    p.extend_from_slice(b"ab");
    let mut b = head(3, 0, 1);
    b.extend_from_slice(&kv_raw(b"s", GT_STRING, &p));
    assert!(parse_err(&b).starts_with("EOF"));

    // キー側の宣言長も同じ経路。
    let mut b = head(3, 0, 1);
    u64b(&mut b, u64::MAX);
    let e = parse_err(&b);
    assert!(e.starts_with("EOF"), "キー u64::MAX 長: {e}");
}

#[test]
fn declared_array_count_beyond_remaining_is_error_before_allocation() {
    let _g = serial();
    for (elem_ty, count) in [
        (GT_U8, u64::MAX),
        (GT_U8, 1 << 40),
        (GT_U64, 10_000_000),
        (GT_STRING, 1_000_000),
    ] {
        let b = build(3, &[kv_array(b"a", elem_ty, count, &[])], &[], 0);
        let mut e = String::new();
        let growth = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.starts_with("EOF"), "elem_ty={elem_ty} count={count}: {e}");
        assert!(growth < 64 * 1024, "elem_ty={elem_ty}: {growth} B 確保した");
    }
}

#[test]
fn nested_and_unknown_array_elem_types_rejected_even_when_empty() {
    let _g = serial();
    // ネスト配列 (要素型 = GT_ARRAY) は要素数 0 でも拒否 (task 2437 の回帰)。
    for count in [0u64, 1] {
        let b = build(3, &[kv_array(b"nest", GT_ARRAY, count, &[])], &[], 0);
        let e = parse_err(&b);
        assert!(e.contains("未知の配列要素型"), "count={count}: {e}");
    }
    // 未知の要素型タグ (13 は gguf_type に無い) も要素数 0 で拒否。
    for ty in [13u32, 0xFFFF_FFFF] {
        let b = build(3, &[kv_array(b"unk", ty, 0, &[])], &[], 0);
        let e = parse_err(&b);
        assert!(e.contains("未知の配列要素型"), "ty={ty}: {e}");
    }
    // 正常なスカラー配列は受理される (誤検出しない)。
    let mut elems = Vec::new();
    for v in [1u8, 2, 3] {
        elems.push(v);
    }
    let b = build(3, &[kv_array(b"ok", GT_U8, 3, &elems)], &[], 0);
    let h = GgufHeader::parse(&b).expect("正常な u8 配列が落ちた");
    match h.get("ok") {
        Some(GgufValue::Arr(v)) => assert_eq!(v.len(), 3),
        other => panic!("配列でない: {other:?}"),
    }
}

#[test]
fn unknown_metadata_type_tag_is_rejected() {
    let _g = serial();
    for ty in [13u32, 0xFFFF_FFFF] {
        let b = build(3, &[kv_raw(b"x", ty, &[])], &[], 0);
        let e = parse_err(&b);
        assert!(e.contains("未知のメタデータ型"), "ty={ty}: {e}");
    }
}

// ===========================================================================
// 4. 不正 UTF-8 / 重複キー / NaN・Inf
// ===========================================================================

#[test]
fn invalid_utf8_keys_and_values_are_lossy_without_panic() {
    let _g = serial();
    // 既存契約: 不正 UTF-8 は置換文字への lossy 変換で受理され、消費長は宣言長のまま。
    let b = build(
        3,
        &[kv_str(&[b'k', 0xFF], &[0xFF, 0xFE]), kv_u64(b"after", 5)],
        &[],
        0,
    );
    let h = GgufHeader::parse(&b).expect("lossy 受理の契約が変わった");
    let lossy_key = "k\u{FFFD}";
    match h.get(lossy_key) {
        Some(GgufValue::Str(s)) => {
            assert_eq!(s, "\u{FFFD}\u{FFFD}", "値の lossy 変換が想定外");
        }
        other => panic!("lossy キーで引けない: {other:?}"),
    }
    // 後続 KV がずれていない (消費長が宣言長どおり)。
    assert_eq!(h.get("after").and_then(|v| v.as_u64()), Some(5));
}

#[test]
fn duplicate_metadata_keys_are_deterministic_last_wins() {
    let _g = serial();
    // 既存契約 (task 4499): 重複キーは後勝ちで決定的。Err ではない。
    let b = build(
        3,
        &[kv_u64(b"dup", 1), kv_u64(b"dup", 2), kv_u64(b"dup", 3)],
        &[],
        0,
    );
    let h = GgufHeader::parse(&b).expect("重複キーで parse が落ちた");
    assert_eq!(h.metadata.len(), 1);
    assert_eq!(h.get("dup").and_then(|v| v.as_u64()), Some(3));
}

#[test]
fn nan_and_inf_metadata_floats_keep_their_bits() {
    let _g = serial();
    // 構造的には正常な浮動小数。NaN/Inf でもパニックせずビット列を保つ。
    let f32_nan = f32::NAN.to_bits();
    let f64_nan = f64::NAN.to_bits();
    let f64_ninf = f64::NEG_INFINITY.to_bits();
    let b = build(
        3,
        &[
            kv_f32(b"f32.nan", f32_nan),
            kv_f32(b"f32.inf", f32::INFINITY.to_bits()),
            kv_f64(b"f64.nan", f64_nan),
            kv_f64(b"f64.ninf", f64_ninf),
        ],
        &[],
        0,
    );
    let h = GgufHeader::parse(&b).expect("NaN/Inf メタデータで parse が落ちた");
    match h.get("f32.nan") {
        Some(GgufValue::F32(v)) => assert_eq!(v.to_bits(), f32_nan),
        other => panic!("f32.nan が F32 でない: {other:?}"),
    }
    match h.get("f32.inf") {
        Some(GgufValue::F32(v)) => assert!(v.is_infinite() && v.is_sign_positive()),
        other => panic!("f32.inf が F32 でない: {other:?}"),
    }
    match h.get("f64.nan") {
        Some(GgufValue::F64(v)) => assert_eq!(v.to_bits(), f64_nan),
        other => panic!("f64.nan が F64 でない: {other:?}"),
    }
    match h.get("f64.ninf") {
        Some(GgufValue::F64(v)) => assert!(v.is_infinite() && v.is_sign_negative()),
        other => panic!("f64.ninf が F64 でない: {other:?}"),
    }
}

// ===========================================================================
// 5. テンソル情報: 次元数・0 次元・桁溢れ・未知型・名前重複
// ===========================================================================

#[test]
fn zero_rank_and_excess_rank_are_rejected() {
    let _g = serial();
    let cases: [(Option<u32>, Vec<u64>); 3] = [
        (Some(0), vec![]),
        (Some(5), vec![1, 1, 1, 1, 1]),
        (Some(u32::MAX), vec![1]),
    ];
    for (n_dims, dims) in cases {
        let t = TensorSpec::new(b"t.weight", &dims, TY_F32, 0);
        let t = match n_dims {
            Some(n) => t.with_n_dims(n),
            None => t,
        };
        let b = build(3, &[], &[t], 64);
        let e = parse_err(&b);
        assert!(e.contains("n_dims"), "n_dims={n_dims:?}: {e}");
    }
}

#[test]
fn zero_extent_dimension_is_bounded_existing_compat() {
    let _g = serial();
    // 既存互換 (task 1979): dims に 0 を含む形状は 1 要素へ丸めて受理。
    // 0 は宣言値のまま保持され、nbytes は 1 要素ぶん。
    let b = build(3, &[], &[TensorSpec::new(b"z.weight", &[0], TY_F32, 0)], 8);
    let h = GgufHeader::parse(&b).expect("dims=[0] が落ちた");
    let t = h.tensor("z.weight").expect("テンソルが無い");
    assert_eq!(t.dims, [0, 1, 1, 1]);
    assert_eq!(t.nbytes, 4);

    // 0 を含むので他次元が u64::MAX でも積は 0 のまま (桁溢れしない)。
    let b = build(
        3,
        &[],
        &[TensorSpec::new(b"z2.weight", &[0, u64::MAX], TY_F32, 0)],
        8,
    );
    let h = GgufHeader::parse(&b).expect("dims=[0, u64::MAX] が落ちた");
    assert_eq!(h.tensor("z2.weight").unwrap().nbytes, 4);
}

#[test]
fn dimension_product_and_nbytes_overflow_are_rejected() {
    let _g = serial();
    let cases: [&[u64]; 4] = [
        &[u64::MAX, 2],
        &[u64::MAX, u64::MAX],
        &[1 << 32, 1 << 32],
        &[u64::MAX / 2, 3],
    ];
    for dims in cases {
        let b = build(
            3,
            &[],
            &[TensorSpec::new(b"huge.weight", dims, TY_F32, 0)],
            64,
        );
        let mut e = String::new();
        let growth = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.contains("次元の積"), "dims={dims:?}: {e}");
        assert!(growth < 64 * 1024, "dims={dims:?}: {growth} B 確保した");
    }
    // 1 次元 u64::MAX は積としては溢れないが、F32 の nbytes = 4*ne が溢れる。
    let b = build(
        3,
        &[],
        &[TensorSpec::new(b"huge1.weight", &[u64::MAX], TY_F32, 0)],
        64,
    );
    let e = parse_err(&b);
    assert!(e.contains("バイト数"), "nbytes 桁溢れが Err でない: {e}");
}

#[test]
fn unknown_ggml_type_is_rejected() {
    let _g = serial();
    // 4 / 5 / 9999 は ggml type として未登録 (from_id が None)。
    for ty in [4u32, 5, 9999, u32::MAX] {
        let b = build(3, &[], &[TensorSpec::new(b"t.weight", &[32], ty, 0)], 64);
        let e = parse_err(&b);
        assert!(e.contains("型 id"), "ty={ty}: {e}");
    }
}

#[test]
fn duplicate_tensor_names_within_one_file_are_rejected() {
    let _g = serial();
    let b = build(
        3,
        &[],
        &[
            TensorSpec::new(b"dup.weight", &[4], TY_F32, 0),
            TensorSpec::new(b"dup.weight", &[4], TY_F32, 16),
        ],
        32,
    );
    let e = parse_err(&b);
    assert!(e.contains("重複"), "重複名が Err でない: {e}");
}

// ===========================================================================
// 6. ファイル経路 (GgufFile::open) も同じ境界で Err
// ===========================================================================

#[test]
fn open_from_disk_rejects_adversarial_headers() {
    let _g = serial();
    let dir = TempDir::new("open");

    // 未対応 version
    let p = dir.write("v4.gguf", &head(4, 0, 0));
    let e = std::panic::catch_unwind(|| GgufFile::open(&p))
        .expect("open がパニックした")
        .err()
        .expect("v4 が開けた");
    assert!(e.0.contains("未対応"), "{}", e.0);

    // 巨大 kv_count
    let p = dir.write("huge.gguf", &head(3, 0, u64::MAX));
    let e = std::panic::catch_unwind(|| GgufFile::open(&p))
        .expect("open がパニックした")
        .err()
        .expect("巨大 kv_count が開けた");
    assert!(e.0.starts_with("EOF"), "{}", e.0);

    // 完全なヘッダを 1 B 削ったもの
    let full = build(
        3,
        &[kv_u64(b"a", 1), kv_u64(b"b", 2)],
        &[TensorSpec::new(b"t.weight", &[4], TY_F32, 0)],
        16,
    );
    let data_start = GgufHeader::parse(&full).expect("full header").data_start as usize;
    let p = dir.write("cut.gguf", &full[..data_start - 1]);
    let e = std::panic::catch_unwind(|| GgufFile::open(&p))
        .expect("open がパニックした")
        .err()
        .expect("切り詰めヘッダが開けた");
    assert!(!e.0.is_empty());

    // 正常なものは開ける (誤検出しない)。
    let p = dir.write("ok.gguf", &full);
    let f = GgufFile::open(&p).expect("正常な GGUF が開けない");
    assert_eq!(f.tensor_bytes("t.weight").expect("bytes").len(), 16);
}

// ===========================================================================
// 7. 全バイト切り詰め + 決定論的変異 fuzz
// ===========================================================================

#[test]
fn every_prefix_truncation_fails_closed_without_panic() {
    let _g = serial();
    let full = build(
        3,
        &[kv_u64(b"a", 1), kv_str(b"b", b"xyz")],
        &[TensorSpec::new(b"t.weight", &[4], TY_F32, 0)],
        16,
    );
    let data_start = GgufHeader::parse(&full).expect("full header").data_start as usize;
    assert!(data_start < full.len());

    let growth = measure_peak_growth(|| {
        for cut in 0..full.len() {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                GgufHeader::parse(&full[..cut])
            }));
            let r = r.unwrap_or_else(|_| panic!("prefix {cut} B でパニックした"));
            if cut < data_start {
                assert!(r.is_err(), "prefix {cut}/{data_start} B が通った");
            } else {
                assert!(r.is_ok(), "データ部を含む prefix {cut} B が落ちた");
            }
        }
    });
    assert!(growth < 256 * 1024, "切り詰め検査で {growth} B 確保した");
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

#[test]
fn deterministic_header_mutation_fuzz_never_panics() {
    let _g = serial();
    let full = build(
        3,
        &[kv_u64(b"a", 1), kv_f32(b"f", 1.5f32.to_bits())],
        &[
            TensorSpec::new(b"t.weight", &[8], TY_F32, 0),
            TensorSpec::new(b"u.weight", &[4, 4], TY_F32, 32),
        ],
        64,
    );
    let data_start = GgufHeader::parse(&full).expect("full header").data_start as usize;
    let mut rng = Rng(0x4714_4714_4714_4714);
    let mut ok = 0usize;
    for case in 0..512 {
        let mut m = full.clone();
        // ヘッダ領域 (data_start より前) を 1..=3 バイト変異させる。
        let flips = 1 + (rng.next() % 3) as usize;
        for _ in 0..flips {
            let idx = (rng.next() as usize) % data_start;
            m[idx] = (rng.next() & 0xFF) as u8;
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(&m)))
            .unwrap_or_else(|_| panic!("変異ケース {case} でパニックした"));
        if let Ok(h) = r {
            ok += 1;
            // 受理された場合も後段の範囲計算がパニックしないこと。
            for name in &h.tensor_order {
                let _ =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| h.tensor_range(name)))
                        .unwrap_or_else(|_| {
                            panic!("変異ケース {case}: tensor_range がパニックした")
                        });
            }
        }
    }
    // 変異の大半はヘッダ破損で Err になるが、無害な変異が 0 件とは限らない。
    // ここでは「全件が Err」ではなく「パニック 0・Err が過半」だけを固定する。
    assert!(ok < 256, "受理された変異が多すぎる ({ok}/512)");
}
