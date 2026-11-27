//! Task 1979: GGUF ヘッダの alignment / テンソルオフセット / 重複キーの境界テスト。
//!
//! `GgufHeader::parse` は先頭バッファだけでヘッダを読める公開 API なので、
//! ここではバイト列を組み立てて渡す (ファイル I/O なし・CPU のみ・決定的)。
//!
//! 対象:
//! - `general.alignment` の既定 32 / 64・128・256 / 不正 0・非 2 の冪 / 上限超過
//! - `data_start` がヘッダ末尾を alignment に切り上げた値になること
//! - テンソル情報の 1D/2D/3D/4D 次元・ゼロ次元・次元積と nbytes の桁溢れ
//! - メタデータキー重複 (後勝ち) とテンソル名重複 (Err)
//! - 壊れた `tensor_count` / `kv_count` が巨大確保せず `Err("EOF...")` になること
//! - `tensor_range` の `data_start + offset` 桁溢れが Err になること
//!
//! デバッグ出力は出さない。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufError, GgufHeader};

const MAGIC: u32 = 0x4655_4747;
const VERSION: u32 = 3;

// gguf.h の enum gguf_type と同一の値
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;

// ggml type id (kquant::GgmlType::from_id)
const TY_F32: u32 = 0;
const TY_Q4_0: u32 = 2;

// ===== 巨大確保の検出 =====
//
// 壊れた宣言数で `Vec::with_capacity` が巨大な領域を確保しないことを、
// 単一確保サイズの上限で確かめる。テスト同士は `serial()` で直列化する。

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

fn serial() -> MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

// ===== ヘッダ組み立て =====

struct Header {
    kvs: Vec<u8>,
    kv_count: u64,
    tensors: Vec<u8>,
    tensor_count: u64,
}

impl Header {
    fn new() -> Self {
        Header {
            kvs: Vec::new(),
            kv_count: 0,
            tensors: Vec::new(),
            tensor_count: 0,
        }
    }

    /// メタデータ KV を 1 件追加する。`val` は型タグを除いた値バイト列。
    fn kv_raw(&mut self, key: &str, ty: u32, val: &[u8]) -> &mut Self {
        self.kvs
            .extend_from_slice(&(key.len() as u64).to_le_bytes());
        self.kvs.extend_from_slice(key.as_bytes());
        self.kvs.extend_from_slice(&ty.to_le_bytes());
        self.kvs.extend_from_slice(val);
        self.kv_count += 1;
        self
    }

    fn kv_u32(&mut self, key: &str, v: u32) -> &mut Self {
        self.kv_raw(key, GT_U32, &v.to_le_bytes())
    }

    fn kv_str(&mut self, key: &str, v: &str) -> &mut Self {
        let mut val = Vec::new();
        val.extend_from_slice(&(v.len() as u64).to_le_bytes());
        val.extend_from_slice(v.as_bytes());
        self.kv_raw(key, GT_STRING, &val)
    }

    /// テンソル情報を 1 件追加する。
    fn tensor(&mut self, name: &str, dims: &[u64], ty_id: u32, offset: u64) -> &mut Self {
        self.tensors
            .extend_from_slice(&(name.len() as u64).to_le_bytes());
        self.tensors.extend_from_slice(name.as_bytes());
        self.tensors
            .extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            self.tensors.extend_from_slice(&d.to_le_bytes());
        }
        self.tensors.extend_from_slice(&ty_id.to_le_bytes());
        self.tensors.extend_from_slice(&offset.to_le_bytes());
        self.tensor_count += 1;
        self
    }

    /// magic / version / 件数 / KV 列 / テンソル列を連結した先頭バッファ。
    fn build(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&MAGIC.to_le_bytes());
        b.extend_from_slice(&VERSION.to_le_bytes());
        b.extend_from_slice(&self.tensor_count.to_le_bytes());
        b.extend_from_slice(&self.kv_count.to_le_bytes());
        b.extend_from_slice(&self.kvs);
        b.extend_from_slice(&self.tensors);
        b
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

/// ヘッダ末尾を `data_start` までゼロで埋めたバッファ。
fn padded(b: Vec<u8>, alignment: u64) -> Vec<u8> {
    let target = align_up(b.len() as u64, alignment) as usize;
    let mut out = b;
    out.resize(target, 0);
    out
}

fn parse(b: &[u8]) -> Result<GgufHeader, GgufError> {
    GgufHeader::parse(b)
}

fn err_text(e: GgufError) -> String {
    e.0
}

// ===== alignment =====

#[test]
fn default_alignment_is_32() {
    let _g = serial();
    let mut h = Header::new();
    h.tensor("a.weight", &[2, 3], TY_F32, 0);
    let raw = h.build();
    let hdr = parse(&padded(raw.clone(), 32)).expect("既定 alignment で parse できるはず");
    assert_eq!(hdr.alignment, 32);
    assert_eq!(hdr.data_start, align_up(raw.len() as u64, 32));
    assert_eq!(hdr.data_start % 32, 0);
    assert!(hdr.data_start >= raw.len() as u64);
    assert!(hdr.data_start - (raw.len() as u64) < 32);
}

#[test]
fn custom_alignments_are_honored() {
    let _g = serial();
    for a in [64u32, 128, 256] {
        let mut h = Header::new();
        h.kv_u32("general.alignment", a);
        h.tensor("a.weight", &[4], TY_F32, 0);
        let raw = h.build();
        let hdr = parse(&padded(raw.clone(), a as u64))
            .unwrap_or_else(|e| panic!("alignment={a} で parse できない: {}", e.0));
        assert_eq!(hdr.alignment, a as u64);
        assert_eq!(hdr.data_start, align_up(raw.len() as u64, a as u64));
        assert_eq!(hdr.data_start % a as u64, 0);
        assert!(hdr.data_start - (raw.len() as u64) < a as u64);
    }
}

#[test]
fn alignment_one_keeps_header_end() {
    let _g = serial();
    let mut h = Header::new();
    h.kv_u32("general.alignment", 1);
    let raw = h.build();
    let hdr = parse(&raw).expect("alignment=1 は 2 の冪なので通る");
    assert_eq!(hdr.alignment, 1);
    assert_eq!(hdr.data_start, raw.len() as u64);
}

#[test]
fn invalid_alignment_is_rejected() {
    let _g = serial();
    for bad in [0u32, 3, 33, 48, 100] {
        let mut h = Header::new();
        h.kv_u32("general.alignment", bad);
        let raw = h.build();
        let e = parse(&raw)
            .err()
            .unwrap_or_else(|| panic!("alignment={bad} が通った"));
        let msg = err_text(e);
        assert!(msg.contains("alignment"), "alignment={bad} のエラー: {msg}");
    }
}

#[test]
fn alignment_upper_bound_is_enforced() {
    let _g = serial();
    // 上限ちょうど (2^24) は通り、+1 は拒否される。
    let mut ok = Header::new();
    ok.kv_u32("general.alignment", 1 << 24);
    let hdr = parse(&ok.build()).expect("alignment=2^24 は上限内");
    assert_eq!(hdr.alignment, 1 << 24);
    assert_eq!(hdr.data_start, 1 << 24);

    let mut bad = Header::new();
    bad.kv_u32("general.alignment", 1 << 25);
    let msg = err_text(parse(&bad.build()).expect_err("2^24 超は拒否"));
    assert!(msg.contains("大きすぎる"), "エラー: {msg}");
}

#[test]
fn data_start_past_eof_needs_no_tensors() {
    let _g = serial();
    // テンソルがあれば data_start がバッファ終端を超えるのは破損。
    let mut h = Header::new();
    h.kv_u32("general.alignment", 256);
    h.tensor("a.weight", &[1], TY_F32, 0);
    let msg = err_text(parse(&h.build()).expect_err("データ部がファイル終端を超えた"));
    assert!(msg.contains("ファイル終端"), "エラー: {msg}");

    // テンソル 0 個ならデータ部を読まないので許される。
    let mut empty = Header::new();
    empty.kv_u32("general.alignment", 256);
    let hdr = parse(&empty.build()).expect("テンソル 0 個は許される");
    assert_eq!(hdr.tensor_order.len(), 0);
    assert!(hdr.data_start > 0);
}

// ===== テンソル情報 =====

#[test]
fn tensor_dims_1d_to_4d() {
    let _g = serial();
    let mut h = Header::new();
    h.tensor("t1", &[7], TY_F32, 0);
    h.tensor("t2", &[3, 5], TY_F32, 28);
    h.tensor("t3", &[2, 3, 4], TY_F32, 88);
    h.tensor("t4", &[2, 3, 2, 5], TY_F32, 184);
    let raw = h.build();
    let hdr = parse(&padded(raw, 32)).expect("parse できるはず");

    let cases: [(&str, [u64; 4], u64, u64); 4] = [
        ("t1", [7, 1, 1, 1], 0, 7 * 4),
        ("t2", [3, 5, 1, 1], 28, 15 * 4),
        ("t3", [2, 3, 4, 1], 88, 24 * 4),
        ("t4", [2, 3, 2, 5], 184, 60 * 4),
    ];
    for (name, dims, offset, nbytes) in cases {
        let t = hdr.tensor(name).unwrap_or_else(|| panic!("{name} が無い"));
        assert_eq!(t.name, name);
        assert_eq!(t.dims, dims, "{name} の dims");
        assert_eq!(t.offset, offset, "{name} の offset");
        assert_eq!(t.nbytes, nbytes, "{name} の nbytes");
        assert_eq!(t.file, 0);
    }
    assert_eq!(hdr.tensor_order, vec!["t1", "t2", "t3", "t4"]);
}

#[test]
fn zero_dim_is_clamped_to_one_element() {
    let _g = serial();
    let mut h = Header::new();
    h.tensor("zero1", &[0], TY_F32, 0);
    h.tensor("zero2", &[0, 5], TY_F32, 0);
    h.tensor("zero3", &[4, 0, 3], TY_F32, 0);
    let raw = h.build();
    let hdr = parse(&padded(raw, 32)).expect("parse できるはず");

    // 次元はそのまま保持し、要素数は 0 ではなく 1 として扱う (ne.max(1))。
    assert_eq!(hdr.tensor("zero1").unwrap().dims, [0, 1, 1, 1]);
    assert_eq!(hdr.tensor("zero1").unwrap().nbytes, 4);
    assert_eq!(hdr.tensor("zero2").unwrap().dims, [0, 5, 1, 1]);
    assert_eq!(hdr.tensor("zero2").unwrap().nbytes, 4);
    assert_eq!(hdr.tensor("zero3").unwrap().dims, [4, 0, 3, 1]);
    assert_eq!(hdr.tensor("zero3").unwrap().nbytes, 4);
}

#[test]
fn quantized_nbytes_rounds_up_to_block() {
    let _g = serial();
    let mut h = Header::new();
    // Q4_0: blck_size 32 / type_size 18。33 要素は 2 ブロック分。
    h.tensor("q.weight", &[33], TY_Q4_0, 0);
    let raw = h.build();
    let hdr = parse(&padded(raw, 32)).expect("parse できるはず");
    let t = hdr.tensor("q.weight").unwrap();
    assert_eq!(t.nbytes, 36);
}

#[test]
fn dim_product_overflow_is_rejected() {
    let _g = serial();
    let mut h = Header::new();
    h.tensor("huge", &[u64::MAX, 2], TY_F32, 0);
    let msg = err_text(parse(&h.build()).expect_err("次元積の桁溢れは拒否"));
    assert!(msg.contains("次元の積"), "エラー: {msg}");
}

#[test]
fn nbytes_overflow_is_rejected() {
    let _g = serial();
    let mut h = Header::new();
    // 要素数は u64 に収まるが * 4 で溢れる。
    h.tensor("huge", &[u64::MAX], TY_F32, 0);
    let msg = err_text(parse(&h.build()).expect_err("nbytes の桁溢れは拒否"));
    assert!(msg.contains("バイト数"), "エラー: {msg}");
}

#[test]
fn tensor_offset_overflow_in_range_is_rejected() {
    let _g = serial();
    let mut h = Header::new();
    h.tensor("t", &[1], TY_F32, u64::MAX);
    let raw = h.build();
    let hdr = parse(&padded(raw, 32)).expect("offset 自体は parse 時に検査しない");
    let msg = err_text(hdr.tensor_range("t").expect_err("加算が桁溢れする"));
    assert!(msg.contains("桁溢れ"), "エラー: {msg}");
}

#[test]
fn tensor_range_is_data_start_plus_offset() {
    let _g = serial();
    let mut h = Header::new();
    h.tensor("t", &[2, 2], TY_F32, 16);
    let raw = h.build();
    let hdr = parse(&padded(raw, 32)).expect("parse できるはず");
    let (start, end) = hdr.tensor_range("t").expect("範囲が取れるはず");
    assert_eq!(start, hdr.data_start + 16);
    assert_eq!(end, start + 16);
}

// ===== 重複キー =====

#[test]
fn duplicate_metadata_key_is_last_wins() {
    let _g = serial();
    let mut h = Header::new();
    h.kv_str("general.name", "first");
    h.kv_str("general.name", "second");
    let raw = h.build();
    let hdr = parse(&raw).expect("重複 KV は Err にしない");
    assert_eq!(hdr.metadata.len(), 1);
    assert_eq!(hdr.get("general.name").unwrap().as_str(), Some("second"));
}

#[test]
fn duplicate_tensor_name_is_rejected() {
    let _g = serial();
    let mut h = Header::new();
    h.tensor("dup.weight", &[1], TY_F32, 0);
    h.tensor("dup.weight", &[2], TY_F32, 4);
    let msg = err_text(parse(&h.build()).expect_err("テンソル名重複は破損"));
    assert!(msg.contains("重複"), "エラー: {msg}");
}

// ===== 壊れた宣言数 =====

/// 宣言数だけ巨大なヘッダを parse し、Err かつ巨大確保なしを確かめる。
fn assert_count_rejected(tensor_count: u64, kv_count: u64) {
    let mut b = Vec::new();
    b.extend_from_slice(&MAGIC.to_le_bytes());
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&tensor_count.to_le_bytes());
    b.extend_from_slice(&kv_count.to_le_bytes());

    MAX_SINGLE.store(0, Ordering::SeqCst);
    let e = parse(&b)
        .err()
        .unwrap_or_else(|| panic!("tensor_count={tensor_count} kv_count={kv_count} が通った"));
    let peak = MAX_SINGLE.load(Ordering::SeqCst);
    assert!(
        peak < (1 << 20),
        "宣言数 {tensor_count}/{kv_count} で {peak} B を確保した"
    );
    let msg = err_text(e);
    assert!(msg.starts_with("EOF"), "エラーは EOF で始まる: {msg}");
}

#[test]
fn corrupt_tensor_count_is_rejected_without_big_alloc() {
    let _g = serial();
    assert_count_rejected(u64::MAX, 0);
    assert_count_rejected(1 << 40, 0);
    assert_count_rejected(1000, 0); // 24 B/件 がバッファ長を超える
}

#[test]
fn corrupt_kv_count_is_rejected_without_big_alloc() {
    let _g = serial();
    assert_count_rejected(0, u64::MAX);
    assert_count_rejected(0, 1 << 40);
    assert_count_rejected(0, 1000); // 12 B/件 がバッファ長を超える
}
